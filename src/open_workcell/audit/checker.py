from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from open_workcell.robotics.spec import (
    CONVEYOR_DRIVE_ACTUATOR,
    CONVEYOR_DRIVE_JOINT,
    REJECT_PUSHER_ACTUATOR,
    REJECT_PUSHER_JOINT,
    WorkcellConfig,
    compile_workcell,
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
    for idx in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, idx) or ""
        if not _SNAKE_RE.match(name):
            bad_names.append(f"body:{name}")
    for idx in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, idx) or ""
        if not _SNAKE_RE.match(name):
            bad_names.append(f"geom:{name}")
    for idx in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, idx) or ""
        if not _SNAKE_RE.match(name):
            bad_names.append(f"site:{name}")
    ok = len(bad_names) == 0
    return AuditCheck(
        name="semantic_snake_case_naming",
        passed=ok,
        detail="All bodies, geoms, and sites use snake_case" if ok else f"Bad names: {bad_names}",
    )


def _check_group_and_collision_separation(model: mujoco.MjModel) -> AuditCheck:
    violations: list[str] = []
    for idx in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, idx) or f"geom_{idx}"
        grp = int(model.geom_group[idx])
        contype = int(model.geom_contype[idx])
        conaff = int(model.geom_conaffinity[idx])
        if grp == 2 and (contype != 0 or conaff != 0):
            violations.append(f"{name}: visual geom has active collision bits")
        if grp == 3 and (contype == 0 or conaff == 0):
            violations.append(f"{name}: collision geom disabled")
    for idx in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, idx) or f"site_{idx}"
        if int(model.site_group[idx]) != 4:
            violations.append(f"{name}: site group is {int(model.site_group[idx])}, expected 4")
    ok = len(violations) == 0
    return AuditCheck(
        name="group_and_collision_separation",
        passed=ok,
        detail="Visual=2 (non-colliding), Collision=3, Sites=4" if ok else "; ".join(violations),
    )


def _check_inertia_and_mass_hygiene(model: mujoco.MjModel) -> AuditCheck:
    violations: list[str] = []
    for idx in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, idx) or f"body_{idx}"
        mass = float(model.body_mass[idx])
        inertia_vals = [float(v) for v in model.body_inertia[idx]]
        if mass <= 0.0:
            violations.append(f"{name}: non-positive mass {mass}")
        if any(v <= 0.0 for v in inertia_vals):
            violations.append(f"{name}: non-positive principal inertia")
        # Triangle inequality for physically realizable rigid-body inertia.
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


def _check_solver_and_contact_defaults(model: mujoco.MjModel) -> AuditCheck:
    ok_dt = abs(float(model.opt.timestep) - 0.002) < 1e-9
    ok_int = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    ok_cone = int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    ok = ok_dt and ok_int and ok_cone
    return AuditCheck(
        name="solver_and_contact_standards",
        passed=ok,
        detail=(
            f"dt={model.opt.timestep:.4f}, integrator={model.opt.integrator}, cone={model.opt.cone}"
        ),
    )


def run_static_audit(config: WorkcellConfig | None = None) -> AuditReport:
    """Run static MuJoCo asset hygiene checks on the compiled v2 MjSpec."""
    model, _ = compile_workcell(config)
    checks = (
        _check_semantic_naming(model),
        _check_group_and_collision_separation(model),
        _check_inertia_and_mass_hygiene(model),
        _check_solver_and_contact_defaults(model),
    )
    return AuditReport(passed=all(c.passed for c in checks), checks=checks)


def run_physics_audit(
    config: WorkcellConfig | None = None,
    *,
    stability_steps: int = 1500,
) -> AuditReport:
    """Run static hygiene plus live physics stability, conveyor transport, and pusher actuation."""
    cfg = config or WorkcellConfig()
    static_report = run_static_audit(cfg)
    model, data = compile_workcell(cfg)
    checks: list[AuditCheck] = list(static_report.checks)

    # 1. Resting stability & zero NaN over stability_steps.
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

    # 2. MDR roller transport moves workpiece_0 forward along +Y and trips pe_aoi photoeye.
    reset_workcell_to_home(model, data, cfg)
    y_start = float(data.body(workpiece_body_name(0)).xpos[1])
    data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 25.0
    aoi_tripped = False
    for _ in range(700):
        mujoco.mj_step(model, data)
        dist = float(data.sensor("pe_aoi").data[0])
        if 0.0 < dist < 0.14:
            aoi_tripped = True
    y_end = float(data.body(workpiece_body_name(0)).xpos[1])
    belt_vel = float(data.sensor(f"jvel_{CONVEYOR_DRIVE_JOINT}").data[0]) * cfg.roller_radius
    moved_m = y_end - y_start
    checks.append(
        AuditCheck(
            name="mdr_conveyor_physical_transport",
            passed=moved_m >= 0.30 and aoi_tripped and belt_vel >= 0.35,
            detail=f"moved={moved_m:.3f} m, belt_vel={belt_vel:.3f} m/s, aoi_tripped={aoi_tripped}",
        )
    )

    # 3. Pneumatic reject pusher physically strikes workpiece_0 off the rollers toward -X.
    reset_workcell_to_home(model, data, cfg)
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
    x_before = float(data.body(workpiece_body_name(0)).xpos[0])
    data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.17
    for _ in range(250):
        mujoco.mj_step(model, data)
    x_after = float(data.body(workpiece_body_name(0)).xpos[0])
    pusher_pos = float(data.sensor(f"jpos_{REJECT_PUSHER_JOINT}").data[0])
    checks.append(
        AuditCheck(
            name="pneumatic_pusher_physical_divert",
            passed=(x_before - x_after) >= 0.08 and pusher_pos >= 0.15,
            detail=f"dx_push={x_before - x_after:.3f} m, pusher_pos={pusher_pos:.3f} m",
        )
    )

    return AuditReport(passed=all(c.passed for c in checks), checks=tuple(checks))
