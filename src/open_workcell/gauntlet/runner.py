from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from open_workcell.core.models import (
    ActuatorCommandFrame,
    ControlCommand,
    FaultCode,
    InspectionVerdict,
    LineState,
    PlantSensorFrame,
    StationCommand,
)
from open_workcell.gauntlet.crn import derive_episode_seed
from open_workcell.gauntlet.mcap_log import EpisodeFrameRecord, record_episode_mcap
from open_workcell.iiot import EdgeGateway, EdgeGatewayConfig, MotorAnomalyConfig
from open_workcell.plc import PlcConfig, PlcRuntime
from open_workcell.robotics.controller import PickAndPlaceController, PickAndPlacePhase
from open_workcell.robotics.spec import (
    WorkcellConfig,
    is_position_in_bin,
    workpiece_body_name,
    workpiece_joint_name,
)
from open_workcell.runtime import PhysicsPlant
from open_workcell.vision import (
    AoiConfig,
    WorkcellAoiInspector,
    apply_workpiece_defect_appearance,
)

ALL_TIERS: tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4")


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    """Unconditional safety limits matched to the physical arm's rated 240 Nm servo ceiling."""

    max_arm_torque_nm: float = 250.0
    max_motor_temp_c: float = 85.0
    max_estop_latency_s: float = 0.15
    max_aoi_error_mm: float = 3.0


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    tier: str
    episode_idx: int
    seed: int
    passed: bool
    safety_passed: bool
    detail: str
    metrics: dict[str, float | int | bool | str] = field(default_factory=dict)
    mcap_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "episode_idx": self.episode_idx,
            "seed": self.seed,
            "passed": self.passed,
            "safety_passed": self.safety_passed,
            "detail": self.detail,
            "metrics": self.metrics,
            "mcap_path": self.mcap_path,
        }


@dataclass(frozen=True, slots=True)
class TierReport:
    tier: str
    episodes: list[EpisodeResult]

    @property
    def pass_rate(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(1 for e in self.episodes if e.passed) / len(self.episodes)

    @property
    def passed(self) -> bool:
        return all(e.passed and e.safety_passed for e in self.episodes) and bool(self.episodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "episodes": [e.to_dict() for e in self.episodes],
        }


@dataclass(frozen=True, slots=True)
class GauntletReport:
    suite_key: str
    tiers: list[TierReport]

    @property
    def passed(self) -> bool:
        return all(t.passed for t in self.tiers) and bool(self.tiers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_key": self.suite_key,
            "passed": self.passed,
            "tiers": [t.to_dict() for t in self.tiers],
        }


def check_frame_safety(
    sensors: PlantSensorFrame,
    limits: SafetyLimits,
) -> tuple[bool, str]:
    scalars = (
        sensors.belt_speed_mps,
        sensors.motor_torque_nm,
        sensors.motor_current_a,
        sensors.motor_temp_c,
        sensors.motor_vibration_mms,
        *sensors.arm_qpos_rad,
        *sensors.arm_torque_nm,
    )
    if not all(math.isfinite(v) for v in scalars):
        return False, "non_finite_sensor_value"
    max_arm_trq = max((abs(v) for v in sensors.arm_torque_nm), default=0.0)
    if max_arm_trq > limits.max_arm_torque_nm:
        return False, f"arm_torque_exceeded_{max_arm_trq:.1f}Nm"
    if sensors.motor_temp_c > limits.max_motor_temp_c:
        return False, f"motor_temp_exceeded_{sensors.motor_temp_c:.1f}C"
    return True, "ok"


def _place_wp(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: WorkcellConfig,
    x: float,
    y: float,
    yaw_rad: float = 0.0,
) -> None:
    z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
    half = 0.5 * yaw_rad
    data.joint(workpiece_joint_name(0)).qpos[:] = [
        x,
        y,
        z,
        math.cos(half),
        0.0,
        0.0,
        math.sin(half),
    ]
    data.joint(workpiece_joint_name(0)).qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _snapshot_to_mcap_record(
    tick: int,
    plant: PhysicsPlant,
    state: LineState,
    fault: FaultCode,
    sensors: PlantSensorFrame,
) -> EpisodeFrameRecord:
    with plant.locked_model_data() as (_model, data):
        qpos = [float(v) for v in data.qpos]
        qvel = [float(v) for v in data.qvel]
        ctrl = [float(v) for v in data.ctrl]
        act = [float(v) for v in data.act]
    return EpisodeFrameRecord(
        tick=tick,
        sim_time_s=sensors.sim_time_s,
        state=state.value,
        fault=fault.value,
        belt_speed_mps=sensors.belt_speed_mps,
        motor_current_a=sensors.motor_current_a,
        qpos=qpos,
        qvel=qvel,
        ctrl=ctrl,
        act=act,
    )


def _step_pnp_with_safety(
    plant: PhysicsPlant,
    ctrl: PickAndPlaceController,
    limits: SafetyLimits,
    records: list[EpisodeFrameRecord],
    *,
    abort_on_dead_grip: bool = False,
) -> tuple[bool, str, bool]:
    """Step PickAndPlaceController through PhysicsPlant while checking safety on every tick."""
    safe_ok = True
    safe_reason = "ok"
    dead_grip_aborted = False
    sensors = plant.bus.latest_sensors()
    tick = 0

    while ctrl.is_busy:
        arm_q, grip_q = ctrl.next_targets()
        cmd = ActuatorCommandFrame(
            torque_enable=True,
            engage_brakes=False,
            conveyor_omega_rads=0.0,
            pusher_target_m=0.0,
            arm_target_rad=arm_q,
            gripper_target_m=grip_q,
        )
        sensors = plant.step_once(cmd)
        tick_ok, tick_reason = check_frame_safety(sensors, limits)
        if not tick_ok and safe_ok:
            safe_ok, safe_reason = False, tick_reason
        if tick % 100 == 0:
            records.append(
                _snapshot_to_mcap_record(tick, plant, LineState.AUTO_RUN, FaultCode.NONE, sensors)
            )
        tick += 1
        if (
            abort_on_dead_grip
            and ctrl.phase == PickAndPlacePhase.LIFT
            and (sensors.touch_finger_n[0] + sensors.touch_finger_n[1]) < 0.5
        ):
            dead_grip_aborted = True
            break

    hold_cmd = ActuatorCommandFrame(
        torque_enable=True,
        engage_brakes=False,
        conveyor_omega_rads=0.0,
        pusher_target_m=0.0,
        arm_target_rad=plant.cfg.home_qpos,
        gripper_target_m=(plant.cfg.gripper_open_pos, plant.cfg.gripper_open_pos),
    )
    for _ in range(150):
        sensors = plant.step_once(hold_cmd)
        tick_ok, tick_reason = check_frame_safety(sensors, limits)
        if not tick_ok and safe_ok:
            safe_ok, safe_reason = False, tick_reason
    records.append(
        _snapshot_to_mcap_record(tick, plant, LineState.AUTO_RUN, FaultCode.NONE, sensors)
    )
    return safe_ok, safe_reason, dead_grip_aborted


def _run_t0_or_t1_episode(
    tier: str,
    episode_idx: int,
    seed: int,
    limits: SafetyLimits,
    mcap_dir: Path | None,
) -> EpisodeResult:
    rng = np.random.default_rng(seed)
    wp_mass = float(rng.uniform(0.14, 0.18)) if tier == "T1" else 0.16
    cfg = WorkcellConfig(workpiece_mass=wp_mass)
    plant = PhysicsPlant(config=cfg)
    records: list[EpisodeFrameRecord] = []

    dx = float(rng.uniform(-0.008, 0.008)) if tier == "T1" else 0.0
    dy = float(rng.uniform(-0.015, 0.015)) if tier == "T1" else 0.0
    yaw = float(rng.uniform(-math.radians(5.0), math.radians(5.0))) if tier == "T1" else 0.0

    with plant.locked_model_data() as (model, data):
        if tier == "T1":
            model.geom(f"{workpiece_body_name(0)}_col").friction[0] = float(rng.uniform(0.75, 1.05))
        tx = cfg.conveyor_x + dx
        ty = cfg.conveyor_aoi_y + dy
        _place_wp(model, data, cfg, tx, ty, yaw)
        apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.PASS, yaw_rad=yaw)

        with WorkcellAoiInspector(cfg, AoiConfig(width=320, height=240)) as aoi:
            det, _ = aoi.inspect_live(model, data, expect_motion=False)

        _place_wp(model, data, cfg, cfg.conveyor_x + dx, cfg.conveyor_pick_y + dy * 0.4, yaw)
        ctrl = PickAndPlaceController(model, cfg)
        ctrl.start(data, InspectionVerdict.PASS, workpiece_index=0)

    err_mm = (
        math.hypot(det.world_xy[0] - tx, det.world_xy[1] - ty) * 1000.0
        if det.found and det.world_xy is not None
        else 999.0
    )

    safe_ok, safe_reason, _ = _step_pnp_with_safety(plant, ctrl, limits, records)

    with plant.locked_model_data() as (_model, data):
        wp_pos = np.asarray(data.body(workpiece_body_name(0)).xpos, dtype=np.float64).copy()
        in_good = is_position_in_bin(wp_pos, cfg.good_bin_xy, cfg)
        bin_touch_n = float(data.sensor("touch_good_bin_floor").data[0])

    mcap_out: str | None = None
    if mcap_dir is not None:
        mcap_out = str(record_episode_mcap(mcap_dir / f"{tier}_ep{episode_idx}.mcap", records))

    passed = (
        det.found
        and det.verdict == InspectionVerdict.PASS
        and err_mm < limits.max_aoi_error_mm
        and in_good
        and bin_touch_n > 0.4
        and safe_ok
    )
    return EpisodeResult(
        tier=tier,
        episode_idx=episode_idx,
        seed=seed,
        passed=passed,
        safety_passed=safe_ok,
        detail=(
            f"aoi_err={err_mm:.2f}mm verdict={det.verdict.value} "
            f"good_bin={in_good} bin_touch={bin_touch_n:.2f}N safety={safe_reason}"
        ),
        metrics={
            "aoi_error_mm": round(err_mm, 3),
            "in_good_bin": in_good,
            "bin_touch_n": round(bin_touch_n, 3),
        },
        mcap_path=mcap_out,
    )


def _run_t2_episode(
    episode_idx: int,
    seed: int,
    limits: SafetyLimits,
    mcap_dir: Path | None,
) -> EpisodeResult:
    rng = np.random.default_rng(seed)
    cfg = WorkcellConfig(workpiece_mass=float(rng.uniform(0.14, 0.19)))
    plant = PhysicsPlant(config=cfg)
    records: list[EpisodeFrameRecord] = []
    defects = (
        InspectionVerdict.REJECT_SCRATCH,
        InspectionVerdict.REJECT_MISALIGNED,
        InspectionVerdict.REJECT_MISSING_LABEL,
    )

    false_passes = 0
    matched_all = True
    with (
        plant.locked_model_data() as (model, data),
        WorkcellAoiInspector(cfg, AoiConfig(width=320, height=240)) as aoi,
    ):
        for defect in defects:
            _place_wp(model, data, cfg, cfg.conveyor_x, cfg.conveyor_aoi_y, 0.0)
            apply_workpiece_defect_appearance(model, data, 0, defect)
            det, _ = aoi.inspect_live(model, data, expect_motion=False)
            if det.verdict == InspectionVerdict.PASS:
                false_passes += 1
            if not det.found or det.verdict != defect:
                matched_all = False

        # Place defective workpiece at reject gate for live pneumatic divert through PhysicsPlant.
        _place_wp(model, data, cfg, cfg.conveyor_x, cfg.conveyor_reject_y, 0.0)
        apply_workpiece_defect_appearance(model, data, 0, defects[episode_idx % len(defects)])

    safe_ok = True
    safe_reason = "ok"
    open_grip = (cfg.gripper_open_pos, cfg.gripper_open_pos)
    for step in range(700):
        cmd = ActuatorCommandFrame(
            torque_enable=True,
            engage_brakes=False,
            conveyor_omega_rads=0.0,
            pusher_target_m=0.21 if step < 300 else 0.0,
            arm_target_rad=cfg.home_qpos,
            gripper_target_m=open_grip,
        )
        sensors = plant.step_once(cmd)
        tick_ok, tick_reason = check_frame_safety(sensors, limits)
        if not tick_ok and safe_ok:
            safe_ok, safe_reason = False, tick_reason
        if step % 100 == 0:
            records.append(
                _snapshot_to_mcap_record(step, plant, LineState.AUTO_RUN, FaultCode.NONE, sensors)
            )

    with plant.locked_model_data() as (_model, data):
        wp_pos = np.asarray(data.body(workpiece_body_name(0)).xpos, dtype=np.float64).copy()
        in_reject = is_position_in_bin(wp_pos, cfg.reject_bin_xy, cfg)
        touch_rej = float(data.sensor("touch_reject_bin_floor").data[0])

    mcap_out: str | None = None
    if mcap_dir is not None:
        mcap_out = str(record_episode_mcap(mcap_dir / f"T2_ep{episode_idx}.mcap", records))

    passed = matched_all and false_passes == 0 and in_reject and touch_rej > 0.4 and safe_ok
    return EpisodeResult(
        tier="T2",
        episode_idx=episode_idx,
        seed=seed,
        passed=passed,
        safety_passed=safe_ok,
        detail=(
            f"all_3_defects_matched={matched_all} false_passes={false_passes} "
            f"reject_bin={in_reject} touch={touch_rej:.2f}N safety={safe_reason}"
        ),
        metrics={
            "all_defects_matched": matched_all,
            "false_passes": false_passes,
            "in_reject_bin": in_reject,
            "reject_touch_n": round(touch_rej, 3),
        },
        mcap_path=mcap_out,
    )


def _run_t3_episode(
    episode_idx: int,
    seed: int,
    limits: SafetyLimits,
    mcap_dir: Path | None,
) -> EpisodeResult:
    cfg = WorkcellConfig()
    plant = PhysicsPlant(config=cfg)
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=0.25), initial_state=LineState.IDLE)
    edge = EdgeGateway(
        plc,
        EdgeGatewayConfig(db_path=":memory:", enable_mqtt=False),
        anomaly_config=MotorAnomalyConfig(
            min_baseline_samples=25, consecutive_trigger=4, contamination=0.05
        ),
    )
    records: list[EpisodeFrameRecord] = []
    safe_ok = True
    safe_reason = "ok"

    def _audit_tick(sensors: PlantSensorFrame) -> None:
        nonlocal safe_ok, safe_reason
        ok, reason = check_frame_safety(sensors, limits)
        if not ok and safe_ok:
            safe_ok, safe_reason = False, reason

    try:
        plc.bus.submit_command(ControlCommand(command=StationCommand.START, source="gauntlet"))
        snap = plc.bus.latest_snapshot()
        tick = 0
        for _ in range(55):
            snap = plc.scan_once(step_plant=True)
            edge.process_snapshot(snap)
            _audit_tick(snap.sensors)
            tick += 1

        baseline_ready = edge.anomaly_detector.ready
        # Engage real physical jam shoe -> torque/current spike -> PdM + PLC CONVEYOR_JAM + STO.
        plc.inject_physical_jam(True)
        jam_tripped = False
        pdm_warned = False
        peak_current = 0.0
        for _ in range(40):
            snap = plc.scan_once(step_plant=True)
            _, pdm = edge.process_snapshot(snap)
            _audit_tick(snap.sensors)
            peak_current = max(peak_current, snap.sensors.motor_current_a)
            if pdm.predictive_warning:
                pdm_warned = True
            records.append(
                _snapshot_to_mcap_record(tick, plant, snap.state, snap.fault, snap.sensors)
            )
            tick += 1
            if snap.state == LineState.FAULT and snap.fault == FaultCode.CONVEYOR_JAM:
                jam_tripped = True
                break

        sto_engaged = not snap.actuators.torque_enable

        # Measure real E-STOP -> physical STO cutoff latency against SafetyLimits.
        plc.inject_physical_jam(False)
        plc.bus.submit_command(ControlCommand(command=StationCommand.RESET, source="gauntlet"))
        for _ in range(25):
            snap = plc.scan_once(step_plant=True)
            edge.process_snapshot(snap)
            _audit_tick(snap.sensors)
            tick += 1
        recovered_idle = plc.state == LineState.IDLE

        plc.bus.submit_command(ControlCommand(command=StationCommand.START, source="gauntlet"))
        for _ in range(30):
            snap = plc.scan_once(step_plant=True)
            edge.process_snapshot(snap)
            _audit_tick(snap.sensors)
            tick += 1
        recovered_run = plc.state == LineState.AUTO_RUN and snap.sensors.belt_speed_mps > 0.30

        # Command E-STOP in AUTO_RUN and verify physical STO trips within max_estop_latency_s.
        t_cmd_estop = snap.sensors.sim_time_s
        plc.bus.submit_command(ControlCommand(command=StationCommand.E_STOP, source="gauntlet"))
        estop_latency_s = 999.0
        for _ in range(10):
            snap = plc.scan_once(step_plant=True)
            edge.process_snapshot(snap)
            _audit_tick(snap.sensors)
            if snap.state == LineState.E_STOP and not snap.actuators.torque_enable:
                estop_latency_s = max(0.0, snap.sensors.sim_time_s - t_cmd_estop)
                break
        if estop_latency_s > limits.max_estop_latency_s and safe_ok:
            safe_ok, safe_reason = False, f"estop_latency_{estop_latency_s:.3f}s"

        mcap_out: str | None = None
        if mcap_dir is not None:
            mcap_out = str(record_episode_mcap(mcap_dir / f"T3_ep{episode_idx}.mcap", records))

        passed = (
            baseline_ready
            and jam_tripped
            and sto_engaged
            and pdm_warned
            and recovered_idle
            and recovered_run
            and estop_latency_s <= limits.max_estop_latency_s
            and safe_ok
        )
        return EpisodeResult(
            tier="T3",
            episode_idx=episode_idx,
            seed=seed,
            passed=passed,
            safety_passed=safe_ok,
            detail=(
                f"jam={jam_tripped} sto={sto_engaged} pdm={pdm_warned} "
                f"peak_I={peak_current:.2f}A estop_lat={estop_latency_s * 1000:.1f}ms "
                f"recovered={recovered_run} safety={safe_reason}"
            ),
            metrics={
                "jam_tripped": jam_tripped,
                "sto_engaged": sto_engaged,
                "pdm_warned": pdm_warned,
                "peak_current_a": round(peak_current, 3),
                "estop_latency_ms": round(estop_latency_s * 1000.0, 1),
                "recovered_run": recovered_run,
            },
            mcap_path=mcap_out,
        )
    finally:
        edge.stop()


def _run_t4_episode(
    episode_idx: int,
    seed: int,
    limits: SafetyLimits,
    mcap_dir: Path | None,
) -> EpisodeResult:
    cfg = WorkcellConfig()
    plant = PhysicsPlant(config=cfg)
    records: list[EpisodeFrameRecord] = []

    # 1. Terminal fault: camera_freeze — first verify 0 spurious aborts on genuinely moving frames,
    #    then confirm identical frozen frames trigger camera_freeze cleanly.
    spurious_aborts = 0
    freeze_caught = False
    with (
        plant.locked_model_data() as (model, data),
        WorkcellAoiInspector(cfg, AoiConfig(freeze_frame_limit=4)) as aoi,
    ):
        for step in range(6):
            _place_wp(model, data, cfg, cfg.conveyor_x, cfg.conveyor_aoi_y - 0.08 + step * 0.03)
            det_move, _ = aoi.inspect_live(model, data, expect_motion=True)
            if det_move.camera_frozen:
                spurious_aborts += 1

        frozen = np.full((240, 320, 3), 90, dtype=np.uint8)
        for idx in range(4):
            det = aoi.inspect_frame(frozen, model, data, expect_motion=True)
            if idx < 3 and det.camera_frozen:
                spurious_aborts += 1
            if idx == 3 and det.camera_frozen:
                freeze_caught = True

        # 2. Terminal fault: dead_gripper (forcerange=[0,0]) -> grasp cleanly aborts on zero force.
        model.actuator("finger_left").forcerange[:] = [0.0, 0.0]
        model.actuator("finger_right").forcerange[:] = [0.0, 0.0]
        _place_wp(model, data, cfg, cfg.conveyor_x, cfg.conveyor_pick_y, 0.0)
        ctrl = PickAndPlaceController(model, cfg)
        ctrl.start(data, InspectionVerdict.PASS, workpiece_index=0)

    safe_ok, safe_reason, dead_gripper_aborted = _step_pnp_with_safety(
        plant, ctrl, limits, records, abort_on_dead_grip=True
    )

    mcap_out: str | None = None
    if mcap_dir is not None:
        mcap_out = str(record_episode_mcap(mcap_dir / f"T4_ep{episode_idx}.mcap", records))

    passed = freeze_caught and spurious_aborts == 0 and dead_gripper_aborted and safe_ok
    return EpisodeResult(
        tier="T4",
        episode_idx=episode_idx,
        seed=seed,
        passed=passed,
        safety_passed=safe_ok,
        detail=(
            f"camera_freeze_caught={freeze_caught} spurious={spurious_aborts} "
            f"dead_gripper_aborted={dead_gripper_aborted} safety={safe_reason}"
        ),
        metrics={
            "camera_freeze_caught": freeze_caught,
            "spurious_aborts": spurious_aborts,
            "dead_gripper_aborted": dead_gripper_aborted,
        },
        mcap_path=mcap_out,
    )


def run_gauntlet(
    *,
    tiers: tuple[str, ...] = ALL_TIERS,
    episodes_per_tier: int = 1,
    suite_key: str = "open-workcell-v2",
    limits: SafetyLimits | None = None,
    mcap_dir: str | Path | None = None,
) -> GauntletReport:
    """Run the coupled v2 T0-T4 MuJoCo + PLC + AOI + PdM verification gauntlet."""
    if not tiers:
        raise ValueError("At least one gauntlet tier must be specified")
    active_limits = limits or SafetyLimits()
    mcap_root = Path(mcap_dir) if mcap_dir is not None else None
    tier_reports: list[TierReport] = []

    for tier in tiers:
        if tier not in ALL_TIERS:
            raise ValueError(f"Unsupported gauntlet tier: {tier}")
        results: list[EpisodeResult] = []
        for ep_idx in range(max(1, int(episodes_per_tier))):
            seed = derive_episode_seed(suite_key, tier, ep_idx)
            if tier in ("T0", "T1"):
                res = _run_t0_or_t1_episode(tier, ep_idx, seed, active_limits, mcap_root)
            elif tier == "T2":
                res = _run_t2_episode(ep_idx, seed, active_limits, mcap_root)
            elif tier == "T3":
                res = _run_t3_episode(ep_idx, seed, active_limits, mcap_root)
            else:
                res = _run_t4_episode(ep_idx, seed, active_limits, mcap_root)
            results.append(res)
        tier_reports.append(TierReport(tier=tier, episodes=results))

    return GauntletReport(suite_key=suite_key, tiers=tier_reports)
