from __future__ import annotations

import math
import threading
from dataclasses import dataclass

from open_workcell.core.bus import WorkcellBus
from open_workcell.core.models import (
    ActuatorCommandFrame,
    ControlCommand,
    FaultCode,
    LineState,
    PlantSensorFrame,
    SafetyInterlockStatus,
    StationCommand,
    WorkcellSnapshot,
)
from open_workcell.core.state_machine import InvalidTransitionError, WorkcellStateMachine
from open_workcell.runtime.plant import PhysicsPlant

_INTERNAL_ONLY_COMMANDS = frozenset({StationCommand.HOME_COMPLETE, StationCommand.TRIGGER_FAULT})
_MOTION_ENABLING_COMMANDS = frozenset(
    {
        StationCommand.INITIALIZE,
        StationCommand.HOME,
        StationCommand.START,
        StationCommand.RESUME,
        StationCommand.ENTER_MANUAL_JOG,
    }
)
_MAX_THERMAL_MULTIPLIER = 10.0


@dataclass(frozen=True, slots=True)
class PlcConfig:
    scan_dt_s: float = 0.02
    default_belt_speed_mps: float = 0.40
    max_belt_speed_mps: float = 0.60
    max_jog_belt_speed_mps: float = 0.25
    jam_current_threshold_a: float = 6.0
    jam_stall_duration_s: float = 0.25
    overheat_temp_c: float = 85.0
    bin_touch_threshold_n: float = 0.4
    home_tolerance_rad: float = 0.03


class PlcRuntime:
    """Coupled 50 Hz PLC scan engine translating live MuJoCo sensors into gated actuator frames."""

    def __init__(
        self,
        plant: PhysicsPlant,
        config: PlcConfig | None = None,
        *,
        initial_state: LineState = LineState.INIT,
    ) -> None:
        self._plant = plant
        self._bus: WorkcellBus = plant.bus
        self._cfg = config or PlcConfig()
        self._sm = WorkcellStateMachine(initial_state=initial_state)
        self._lock = threading.RLock()

        self._safety = SafetyInterlockStatus()
        self._belt_speed_sp_mps = self._cfg.default_belt_speed_mps
        self._conveyor_enabled = True
        self._pusher_override = False
        self._jog_arm_rad = self._plant.cfg.home_qpos
        self._jog_gripper_m = self._plant.cfg.gripper_open_pos
        self._auto_arm_rad = self._plant.cfg.home_qpos
        self._auto_gripper_m = (
            self._plant.cfg.gripper_open_pos,
            self._plant.cfg.gripper_open_pos,
        )
        self._pause_arm_rad = self._plant.cfg.home_qpos
        self._pause_gripper_m = (
            self._plant.cfg.gripper_open_pos,
            self._plant.cfg.gripper_open_pos,
        )
        self._jam_active_injected = False
        self._thermal_load_multiplier = 1.0
        self._jam_timer_s = 0.0

        self._total_parts = 0
        self._good_parts = 0
        self._rejected_parts = 0
        self._good_touch_prev = False
        self._reject_touch_prev = False
        self._oee = 0.0
        self._anomaly_score = 0.0
        self._is_anomaly = False

    @property
    def bus(self) -> WorkcellBus:
        return self._bus

    @property
    def plant(self) -> PhysicsPlant:
        return self._plant

    @property
    def state(self) -> LineState:
        with self._lock:
            return self._sm.state

    @property
    def fault(self) -> FaultCode:
        with self._lock:
            return self._sm.fault

    @property
    def belt_speed_setpoint_mps(self) -> float:
        with self._lock:
            return self._belt_speed_sp_mps

    @property
    def conveyor_enabled(self) -> bool:
        with self._lock:
            return self._conveyor_enabled

    @property
    def pusher_override(self) -> bool:
        with self._lock:
            return self._pusher_override

    @property
    def jam_injected(self) -> bool:
        with self._lock:
            return self._jam_active_injected

    @property
    def thermal_load_multiplier(self) -> float:
        with self._lock:
            return self._thermal_load_multiplier

    def set_safety_interlocks(self, safety: SafetyInterlockStatus) -> None:
        with self._lock:
            self._safety = safety
            if not safety.chain_ok and self._sm.state != LineState.E_STOP:
                self._sm.apply(StationCommand.E_STOP)

    def set_conveyor_enable(self, enabled: bool) -> None:
        with self._lock:
            self._conveyor_enabled = bool(enabled)

    def set_belt_speed_setpoint(self, speed_mps: float) -> None:
        val = float(speed_mps)
        if not math.isfinite(val):
            return
        with self._lock:
            self._belt_speed_sp_mps = max(0.0, min(self._cfg.max_belt_speed_mps, val))

    def set_pusher_override(self, extend: bool) -> None:
        with self._lock:
            self._pusher_override = bool(extend)

    def set_jog_targets(
        self,
        arm_rad: tuple[float, ...] | None = None,
        gripper_m: float | None = None,
    ) -> None:
        with self._lock:
            if arm_rad is not None and len(arm_rad) == 6:
                parsed = tuple(float(v) for v in arm_rad)
                if all(math.isfinite(v) for v in parsed):
                    self._jog_arm_rad = parsed
            if gripper_m is not None:
                grip = float(gripper_m)
                if math.isfinite(grip):
                    self._jog_gripper_m = max(0.005, min(0.038, grip))

    def set_auto_targets(
        self,
        arm_rad: tuple[float, ...] | None = None,
        gripper_m: tuple[float, float] | None = None,
    ) -> None:
        with self._lock:
            if arm_rad is not None and len(arm_rad) == 6:
                parsed = tuple(float(v) for v in arm_rad)
                if all(math.isfinite(v) for v in parsed):
                    self._auto_arm_rad = parsed
            if gripper_m is not None:
                g0, g1 = float(gripper_m[0]), float(gripper_m[1])
                if math.isfinite(g0) and math.isfinite(g1):
                    self._auto_gripper_m = (
                        max(0.005, min(0.038, g0)),
                        max(0.005, min(0.038, g1)),
                    )

    def inject_physical_jam(self, active: bool) -> None:
        with self._lock:
            self._jam_active_injected = bool(active)
        self._plant.set_physical_jam(active)

    def set_thermal_load(self, multiplier: float) -> None:
        val = float(multiplier)
        if not math.isfinite(val):
            return
        clamped = max(1.0, min(_MAX_THERMAL_MULTIPLIER, val))
        with self._lock:
            self._thermal_load_multiplier = clamped
        self._plant.set_thermal_load_multiplier(clamped)

    def update_analytics(self, *, oee: float, anomaly_score: float, is_anomaly: bool) -> None:
        oee_f = float(oee)
        score_f = float(anomaly_score)
        if not (math.isfinite(oee_f) and math.isfinite(score_f)):
            return
        with self._lock:
            self._oee = max(0.0, min(1.0, oee_f))
            self._anomaly_score = score_f
            self._is_anomaly = bool(is_anomaly)

    def _physical_fault_cleared_locked(self, sensors: PlantSensorFrame) -> bool:
        return (
            (not self._jam_active_injected)
            and sensors.motor_temp_c < self._cfg.overheat_temp_c - 5.0
            and not sensors.unexpected_arm_contact
        )

    def _apply_command_payload_locked(self, cmd: ControlCommand) -> None:
        if cmd.belt_speed_sp_mps is not None and math.isfinite(cmd.belt_speed_sp_mps):
            self._belt_speed_sp_mps = max(
                0.0, min(self._cfg.max_belt_speed_mps, float(cmd.belt_speed_sp_mps))
            )
        if cmd.pusher_override is not None:
            self._pusher_override = bool(cmd.pusher_override)
        if cmd.jog_arm_rad is not None and len(cmd.jog_arm_rad) == 6:
            parsed = tuple(float(v) for v in cmd.jog_arm_rad)
            if all(math.isfinite(v) for v in parsed):
                self._jog_arm_rad = parsed
        if cmd.jog_gripper_m is not None and math.isfinite(cmd.jog_gripper_m):
            self._jog_gripper_m = max(0.005, min(0.038, float(cmd.jog_gripper_m)))

    def _process_command_locked(self, cmd: ControlCommand, sensors: PlantSensorFrame) -> None:
        if cmd.command in _INTERNAL_ONLY_COMMANDS:
            return
        self._apply_command_payload_locked(cmd)
        prev_state = self._sm.state
        try:
            self._sm.apply(
                cmd.command,
                fault=cmd.fault,
                safety=self._safety,
                physical_fault_cleared=self._physical_fault_cleared_locked(sensors),
            )
        except InvalidTransitionError:
            return
        if self._sm.state == LineState.PAUSE and prev_state != LineState.PAUSE:
            self._pause_arm_rad = sensors.arm_qpos_rad
            self._pause_gripper_m = sensors.gripper_qpos_m

    def _drain_and_process_commands_locked(
        self, commands: list[ControlCommand], sensors: PlantSensorFrame
    ) -> None:
        if any(cmd.command == StationCommand.E_STOP for cmd in commands):
            self._process_command_locked(
                ControlCommand(command=StationCommand.E_STOP, source="priority"), sensors
            )
            return

        stop_seen = False
        for cmd in commands:
            if cmd.command == StationCommand.STOP:
                stop_seen = True
                self._process_command_locked(cmd, sensors)
                continue
            if stop_seen and cmd.command in _MOTION_ENABLING_COMMANDS:
                continue
            self._process_command_locked(cmd, sensors)

    def _active_commanded_belt_speed_locked(self) -> float:
        if not self._conveyor_enabled:
            return 0.0
        if self._sm.state == LineState.AUTO_RUN:
            return self._belt_speed_sp_mps
        if self._sm.state == LineState.MANUAL_JOG:
            return min(self._belt_speed_sp_mps, self._cfg.max_jog_belt_speed_mps)
        return 0.0

    def _detect_physical_faults_locked(self, sensors: PlantSensorFrame, dt_s: float) -> None:
        if not self._safety.chain_ok and self._sm.state != LineState.E_STOP:
            self._sm.apply(StationCommand.E_STOP)
            return

        if self._sm.state in (LineState.E_STOP, LineState.FAULT):
            self._jam_timer_s = 0.0
            return

        if sensors.motor_temp_c >= self._cfg.overheat_temp_c:
            self._sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.MOTOR_OVERHEAT)
            return

        if sensors.unexpected_arm_contact:
            self._sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.ROBOT_COLLISION)
            return

        cmd_speed = self._active_commanded_belt_speed_locked()
        jammed_sample = cmd_speed > 0.05 and (
            sensors.motor_current_a >= self._cfg.jam_current_threshold_a
            or sensors.belt_speed_mps < 0.25 * cmd_speed
        )
        self._jam_timer_s = self._jam_timer_s + dt_s if jammed_sample else 0.0
        if self._jam_timer_s >= self._cfg.jam_stall_duration_s:
            self._jam_timer_s = 0.0
            self._sm.apply(StationCommand.TRIGGER_FAULT, fault=FaultCode.CONVEYOR_JAM)

    def _update_part_counters_locked(self, sensors: PlantSensorFrame) -> None:
        good_now = sensors.touch_good_bin_n >= self._cfg.bin_touch_threshold_n
        rej_now = sensors.touch_reject_bin_n >= self._cfg.bin_touch_threshold_n
        if good_now and not self._good_touch_prev:
            self._good_parts += 1
            self._total_parts += 1
        if rej_now and not self._reject_touch_prev:
            self._rejected_parts += 1
            self._total_parts += 1
        self._good_touch_prev = good_now
        self._reject_touch_prev = rej_now

    def _check_homing_complete_locked(self, sensors: PlantSensorFrame) -> None:
        if self._sm.state != LineState.HOMING:
            return
        home_q = self._plant.cfg.home_qpos
        max_arm_err = max(
            abs(cur - ref) for cur, ref in zip(sensors.arm_qpos_rad, home_q, strict=True)
        )
        if (
            max_arm_err <= self._cfg.home_tolerance_rad
            and sensors.pusher_pos_m <= 0.01
            and sensors.belt_speed_mps <= 0.02
            and self._safety.chain_ok
        ):
            self._sm.apply(StationCommand.HOME_COMPLETE, safety=self._safety)

    def _build_actuator_frame_locked(self, sensors: PlantSensorFrame) -> ActuatorCommandFrame:
        state = self._sm.state
        cfg = self._plant.cfg
        open_grip = (cfg.gripper_open_pos, cfg.gripper_open_pos)

        if state in (LineState.E_STOP, LineState.FAULT):
            return ActuatorCommandFrame(
                torque_enable=False,
                engage_brakes=True,
                conveyor_omega_rads=0.0,
                pusher_target_m=0.0,
                arm_target_rad=sensors.arm_qpos_rad,
                gripper_target_m=sensors.gripper_qpos_m,
            )

        if state == LineState.AUTO_RUN:
            speed = self._active_commanded_belt_speed_locked()
            return ActuatorCommandFrame(
                torque_enable=True,
                engage_brakes=False,
                conveyor_omega_rads=speed / cfg.roller_radius,
                pusher_target_m=0.21 if self._pusher_override else 0.0,
                arm_target_rad=self._auto_arm_rad,
                gripper_target_m=self._auto_gripper_m,
            )

        if state == LineState.MANUAL_JOG:
            speed = self._active_commanded_belt_speed_locked()
            return ActuatorCommandFrame(
                torque_enable=True,
                engage_brakes=False,
                conveyor_omega_rads=speed / cfg.roller_radius,
                pusher_target_m=0.21 if self._pusher_override else 0.0,
                arm_target_rad=self._jog_arm_rad,
                gripper_target_m=(self._jog_gripper_m, self._jog_gripper_m),
            )

        if state == LineState.PAUSE:
            return ActuatorCommandFrame(
                torque_enable=True,
                engage_brakes=False,
                conveyor_omega_rads=0.0,
                pusher_target_m=0.0,
                arm_target_rad=self._pause_arm_rad,
                gripper_target_m=self._pause_gripper_m,
            )

        return ActuatorCommandFrame(
            torque_enable=True,
            engage_brakes=False,
            conveyor_omega_rads=0.0,
            pusher_target_m=0.0,
            arm_target_rad=cfg.home_qpos,
            gripper_target_m=open_grip,
        )

    def scan_once(self, *, step_plant: bool = True) -> WorkcellSnapshot:
        """Execute one PLC scan cycle (50 Hz -> 10 MuJoCo 500 Hz physics steps when coupled)."""
        with self._lock:
            sensors = self._bus.latest_sensors()
            commands = self._bus.drain_commands()
            self._drain_and_process_commands_locked(commands, sensors)
            self._detect_physical_faults_locked(sensors, self._cfg.scan_dt_s)
            self._check_homing_complete_locked(sensors)
            was_sto = self._sm.state in (LineState.E_STOP, LineState.FAULT)
            actuators = self._build_actuator_frame_locked(sensors)
            self._bus.publish_actuators(actuators)

        if step_plant:
            substeps = max(1, round(self._cfg.scan_dt_s / self._plant.cfg.timestep))
            sensors = self._plant.step_n(substeps, actuators)
        else:
            sensors = self._bus.latest_sensors()

        newly_tripped_sto = False
        with self._lock:
            self._update_part_counters_locked(sensors)
            self._detect_physical_faults_locked(sensors, 0.0)
            now_sto = self._sm.state in (LineState.E_STOP, LineState.FAULT)
            if now_sto and not was_sto:
                newly_tripped_sto = True
                actuators = self._build_actuator_frame_locked(sensors)
                self._bus.publish_actuators(actuators)

        if newly_tripped_sto and step_plant:
            sensors = self._plant.step_once(actuators)

        with self._lock:
            snap_args = (
                self._sm.state,
                self._sm.fault,
                self._safety,
                self._total_parts,
                self._good_parts,
                self._rejected_parts,
                self._oee,
                self._anomaly_score,
                self._is_anomaly,
            )

        return self._bus.publish_snapshot(
            state=snap_args[0],
            fault=snap_args[1],
            safety=snap_args[2],
            sensors=sensors,
            actuators=actuators,
            total_parts=snap_args[3],
            good_parts=snap_args[4],
            rejected_parts=snap_args[5],
            oee=snap_args[6],
            anomaly_score=snap_args[7],
            is_anomaly=snap_args[8],
        )


def clamp_i16(value: float) -> int:
    if not math.isfinite(value):
        return 0
    return max(-32768, min(32767, round(value)))


def clamp_u16(value: float) -> int:
    if not math.isfinite(value):
        return 0
    return max(0, min(65535, round(value)))


def rad_to_mrad_i16(rad: float) -> int:
    if not math.isfinite(rad):
        return 0
    return clamp_i16(rad * 1000.0)
