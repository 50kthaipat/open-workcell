from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from open_workcell.robotics.spec import (
    CONVEYOR_DRIVE_ACTUATOR,
    CONVEYOR_DRIVE_JOINT,
    EE_SITE_NAME,
    GRIPPER_JOINT_NAMES,
    JAM_SHOE_ACTUATOR,
    REJECT_PUSHER_ACTUATOR,
    REJECT_PUSHER_JOINT,
    WorkcellConfig,
    compile_workcell,
    is_photoeye_triggered,
    is_position_in_bin,
    reset_workcell_to_home,
    workpiece_body_name,
    workpiece_joint_name,
)

_SNAKE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class AuditCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class AuditReport:
    passed: bool
    checks: tuple[AuditCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }


def _check_semantic_naming(model: mujoco.MjModel) -> AuditCheck:
    bad_names: list[str] = []
    domains = (
        (mujoco.mjtObj.mjOBJ_BODY, 1, int(model.nbody), "body"),
        (mujoco.mjtObj.mjOBJ_GEOM, 0, int(model.ngeom), "geom"),
        (mujoco.mjtObj.mjOBJ_SITE, 0, int(model.nsite), "site"),
    )
    for obj_type, start, stop, label in domains:
        for idx in range(start, stop):
            name = mujoco.mj_id2name(model, obj_type, idx) or ""
            if not _SNAKE_RE.match(name):
                bad_names.append(f"{label}:{name}")
    ok = len(bad_names) == 0
    return AuditCheck(
        name="semantic_snake_case_naming",
        passed=ok,
        detail="All bodies, geoms, and sites use snake_case" if ok else f"Bad names: {bad_names}",
    )


def _check_group_and_collision_separation(model: mujoco.MjModel) -> AuditCheck:
    violations: list[str] = []
    for idx in range(int(model.ngeom)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, idx) or f"geom_{idx}"
        grp = int(model.geom_group[idx])
        contype = int(model.geom_contype[idx])
        conaff = int(model.geom_conaffinity[idx])
        alpha = float(model.geom_rgba[idx][3])
        if grp in (0, 1) and name != "floor":
            violations.append(f"{name}: non-floor geom in group {grp}")
        elif grp == 2 and (contype != 0 or conaff != 0):
            violations.append(f"{name}: visual geom has active collision bits")
        elif grp == 3 and (contype == 0 or conaff == 0 or alpha <= 0.0):
            violations.append(f"{name}: collider disabled or invisible")
    for idx in range(int(model.nsite)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, idx) or f"site_{idx}"
        alpha = float(model.site_rgba[idx][3])
        if int(model.site_group[idx]) != 4 or alpha <= 0.0:
            violations.append(f"{name}: site must be visible in group 4")
    ok = len(violations) == 0
    return AuditCheck(
        name="group_and_collision_separation",
        passed=ok,
        detail="Visual=2 (non-colliding), Collision=3 (visible), Sites=4 (visible)"
        if ok
        else "; ".join(violations[:5]),
    )


def _check_inertia_and_mass_hygiene(model: mujoco.MjModel) -> AuditCheck:
    violations: list[str] = []
    for idx in range(1, int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, idx) or f"body_{idx}"
        mass = float(model.body_mass[idx])
        inertia_vals = [float(v) for v in model.body_inertia[idx]]
        if mass <= 0.0 or any(v <= 0.0 for v in inertia_vals):
            violations.append(f"{name}: non-positive mass/inertia")
            continue
        i0, i1, i2 = sorted(inertia_vals)
        if i0 + i1 < i2 - 1e-9:
            violations.append(f"{name}: inertia violates triangle inequality")
    ok = len(violations) == 0
    return AuditCheck(
        name="mass_and_inertia_validity",
        passed=ok,
        detail="All dynamic bodies have positive mass and valid inertia"
        if ok
        else "; ".join(violations[:5]),
    )


def _check_solver_and_contact_defaults(model: mujoco.MjModel, cfg: WorkcellConfig) -> AuditCheck:
    dt = float(model.opt.timestep)
    ok_dt = abs(dt - cfg.timestep) < 1e-9
    ok_int = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    ok_cone = int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    ok_imp = float(model.opt.impratio) >= 5.0
    min_solref = min(float(model.geom_solref[i][0]) for i in range(int(model.ngeom)))
    ok_solref = min_solref >= 2.0 * dt - 1e-9
    ok = ok_dt and ok_int and ok_cone and ok_imp and ok_solref
    return AuditCheck(
        name="solver_and_contact_standards",
        passed=ok,
        detail=(
            f"dt={dt:.4f}, integrator={model.opt.integrator}, "
            f"cone={model.opt.cone}, min_solref={min_solref:.4f}"
        ),
    )


def _run_static_checks(model: mujoco.MjModel, cfg: WorkcellConfig) -> tuple[AuditCheck, ...]:
    return (
        _check_semantic_naming(model),
        _check_group_and_collision_separation(model),
        _check_inertia_and_mass_hygiene(model),
        _check_solver_and_contact_defaults(model, cfg),
    )


def run_static_audit(config: WorkcellConfig | None = None) -> AuditReport:
    """Run static MuJoCo asset hygiene checks on the compiled v2 MjSpec."""
    cfg = config or WorkcellConfig()
    model, _ = compile_workcell(cfg)
    checks = _run_static_checks(model, cfg)
    return AuditReport(passed=all(c.passed for c in checks), checks=checks)


def _check_home_contacts_and_arm_motion(
    model: mujoco.MjModel, data: mujoco.MjData, cfg: WorkcellConfig
) -> AuditCheck:
    reset_workcell_to_home(model, data, cfg)
    bad_contacts: list[str] = []
    for idx in range(int(data.ncon)):
        c = data.contact[idx]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
        pair = f"{g1}<->{g2}"
        if "workpiece_" not in pair:
            bad_contacts.append(pair)

    data.actuator("shoulder_pan").ctrl[0] = 0.6
    for _ in range(300):
        mujoco.mj_step(model, data)
    pan_pos = float(data.joint("shoulder_pan").qpos[0])
    ok = len(bad_contacts) == 0 and abs(pan_pos - 0.6) < 0.05
    return AuditCheck(
        name="home_clearance_and_arm_pan",
        passed=ok,
        detail=f"unexpected_contacts={bad_contacts}, pan_qpos={pan_pos:.3f} rad",
    )


def _check_gripper_touch_sensors(
    model: mujoco.MjModel, data: mujoco.MjData, cfg: WorkcellConfig
) -> AuditCheck:
    reset_workcell_to_home(model, data, cfg)
    ee_pos = data.site(EE_SITE_NAME).xpos.copy()
    data.joint(workpiece_joint_name(0)).qpos[:] = [
        float(ee_pos[0]),
        float(ee_pos[1]),
        float(ee_pos[2]),
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    mujoco.mj_forward(model, data)
    for finger in GRIPPER_JOINT_NAMES:
        data.actuator(finger).ctrl[0] = cfg.gripper_closed_pos
    peak_left = 0.0
    peak_right = 0.0
    for _ in range(120):
        mujoco.mj_step(model, data)
        peak_left = max(peak_left, float(data.sensor("touch_finger_left").data[0]))
        peak_right = max(peak_right, float(data.sensor("touch_finger_right").data[0]))
    ok = peak_left > 2.0 and peak_right > 2.0
    return AuditCheck(
        name="gripper_touch_sensors_live",
        passed=ok,
        detail=f"peak_left={peak_left:.2f} N, peak_right={peak_right:.2f} N",
    )


def _check_conveyor_transport_and_vibration(
    model: mujoco.MjModel, data: mujoco.MjData, cfg: WorkcellConfig
) -> AuditCheck:
    reset_workcell_to_home(model, data, cfg)
    y_start = float(data.body(workpiece_body_name(0)).xpos[1])
    empty_aoi = is_photoeye_triggered(float(data.sensor("pe_aoi").data[0]))

    data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 25.0
    aoi_tripped = False
    accel_y_samples: list[float] = []
    for _ in range(700):
        mujoco.mj_step(model, data)
        if is_photoeye_triggered(float(data.sensor("pe_aoi").data[0])):
            aoi_tripped = True
        accel_y_samples.append(float(data.sensor("accel_motor_mount").data[1]))

    y_end = float(data.body(workpiece_body_name(0)).xpos[1])
    belt_vel = float(data.sensor(f"jvel_{CONVEYOR_DRIVE_JOINT}").data[0]) * cfg.roller_radius
    moved_m = y_end - y_start
    vib_std = float(np.std(accel_y_samples[-200:]))

    # Engage physical jam shoe and confirm real torque spike on drive shaft.
    nominal_torque = abs(float(data.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0]))
    data.actuator(JAM_SHOE_ACTUATOR).ctrl[0] = 0.016
    peak_jam_torque = 0.0
    for _ in range(150):
        mujoco.mj_step(model, data)
        peak_jam_torque = max(
            peak_jam_torque,
            abs(float(data.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0])),
        )

    ok = (
        (not empty_aoi)
        and moved_m >= 0.30
        and aoi_tripped
        and belt_vel >= 0.35
        and vib_std > 0.05
        and peak_jam_torque > nominal_torque * 2.5
    )
    return AuditCheck(
        name="mdr_transport_vibration_and_jam_torque",
        passed=ok,
        detail=(
            f"moved={moved_m:.3f} m, belt_vel={belt_vel:.3f} m/s, aoi={aoi_tripped}, "
            f"vib_std={vib_std:.3f}, jam={peak_jam_torque:.1f}/{nominal_torque:.1f} Nm"
        ),
    )


def _check_pneumatic_reject_divert(
    model: mujoco.MjModel, data: mujoco.MjData, cfg: WorkcellConfig
) -> AuditCheck:
    reset_workcell_to_home(model, data, cfg)
    expected_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2]
    data.joint(workpiece_joint_name(0)).qpos[:] = [
        cfg.conveyor_x,
        cfg.conveyor_reject_y,
        expected_z + 0.001,
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    mujoco.mj_forward(model, data)
    data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.21
    peak_pusher_touch = 0.0
    peak_bin_touch = 0.0
    for _ in range(450):
        mujoco.mj_step(model, data)
        peak_pusher_touch = max(peak_pusher_touch, float(data.sensor("touch_pusher_face").data[0]))
        peak_bin_touch = max(peak_bin_touch, float(data.sensor("touch_reject_bin_floor").data[0]))

    wp_pos = np.asarray(data.body(workpiece_body_name(0)).xpos, dtype=np.float64)
    in_reject_bin = is_position_in_bin(wp_pos, cfg.reject_bin_xy, cfg)
    pusher_pos = float(data.sensor(f"jpos_{REJECT_PUSHER_JOINT}").data[0])
    ok = in_reject_bin and pusher_pos >= 0.18 and peak_pusher_touch > 1.0 and peak_bin_touch > 0.5
    return AuditCheck(
        name="pneumatic_pusher_physical_divert",
        passed=ok,
        detail=(
            f"in_reject_bin={in_reject_bin}, wp={np.round(wp_pos, 3).tolist()}, "
            f"pusher_touch={peak_pusher_touch:.2f} N, bin_touch={peak_bin_touch:.2f} N"
        ),
    )


def run_physics_audit(
    config: WorkcellConfig | None = None,
    *,
    stability_steps: int = 1000,
) -> AuditReport:
    """Run static hygiene plus live physics stability, sensor, transport, jam, and divert checks."""
    cfg = config or WorkcellConfig()
    model, data = compile_workcell(cfg)
    checks: list[AuditCheck] = list(_run_static_checks(model, cfg))

    for _ in range(stability_steps):
        mujoco.mj_step(model, data)
    finite_ok = (
        bool(np.isfinite(data.qpos).all())
        and bool(np.isfinite(data.qvel).all())
        and bool(np.isfinite(data.sensordata).all())
    )
    wp0_z = float(data.body(workpiece_body_name(0)).xpos[2])
    expected_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2]
    settle_err_mm = abs(wp0_z - expected_z) * 1000.0
    checks.append(
        AuditCheck(
            name="resting_stability_and_settle",
            passed=finite_ok and settle_err_mm <= 2.5,
            detail=f"finite={finite_ok}, settle_err={settle_err_mm:.2f} mm",
        )
    )

    checks.append(_check_home_contacts_and_arm_motion(model, data, cfg))
    checks.append(_check_gripper_touch_sensors(model, data, cfg))
    checks.append(_check_conveyor_transport_and_vibration(model, data, cfg))
    checks.append(_check_pneumatic_reject_divert(model, data, cfg))

    return AuditReport(passed=all(c.passed for c in checks), checks=tuple(checks))
