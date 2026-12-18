from __future__ import annotations

import json

import mujoco
from typer.testing import CliRunner

from open_workcell.audit import run_physics_audit, run_static_audit
from open_workcell.cli.main import app
from open_workcell.robotics import (
    ALL_ACTUATOR_NAMES,
    CONVEYOR_DRIVE_ACTUATOR,
    JAM_BLOCK_JOINT_NAME,
    PHOTOEYE_SENSOR_NAMES,
    WORKPIECE_POOL_SIZE,
    WorkcellConfig,
    compile_workcell,
    workpiece_body_name,
)


def test_v2_workcell_compiles_with_all_named_sensors_and_actuators() -> None:
    cfg = WorkcellConfig()
    _model, data = compile_workcell(cfg)

    for act_name in ALL_ACTUATOR_NAMES:
        assert data.actuator(act_name).ctrl.shape == (1,)
        assert data.sensor(f"afrc_{act_name}").data.shape == (1,)

    for pe_name in PHOTOEYE_SENSOR_NAMES:
        assert data.sensor(pe_name).data.shape == (1,)

    assert data.sensor("accel_motor_mount").data.shape == (3,)
    for idx in range(WORKPIECE_POOL_SIZE):
        assert data.body(workpiece_body_name(idx)).xpos.shape == (3,)


def test_physical_jam_block_spikes_real_conveyor_actuator_torque() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)

    # Measure nominal unloaded running torque.
    data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 20.0
    for _ in range(250):
        mujoco.mj_step(model, data)
    nominal_torque = abs(float(data.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0]))

    # Drop the 8 kg physical jam block onto the rollers directly against the side rail.
    data.joint(JAM_BLOCK_JOINT_NAME).qpos[:] = [
        cfg.conveyor_x,
        -0.10,
        cfg.conveyor_top_z + 0.042,
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    data.joint(JAM_BLOCK_JOINT_NAME).qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    peak_jam_torque = 0.0
    for _ in range(250):
        mujoco.mj_step(model, data)
        peak_jam_torque = max(
            peak_jam_torque,
            abs(float(data.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0])),
        )

    assert peak_jam_torque > nominal_torque * 1.5
    assert peak_jam_torque > 2.5


def test_workcell_static_and_physics_audit_pass_and_cli_reports_json() -> None:
    static_report = run_static_audit()
    assert static_report.passed, static_report.to_dict()

    physics_report = run_physics_audit(stability_steps=800)
    assert physics_report.passed, physics_report.to_dict()

    runner = CliRunner()
    res = runner.invoke(app, ["audit", "--static-only", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["passed"] is True
    assert len(payload["checks"]) == 4
