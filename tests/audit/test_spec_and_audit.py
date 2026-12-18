from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest
from typer.testing import CliRunner

from open_workcell.audit import AuditCheck, AuditReport, run_physics_audit, run_static_audit
from open_workcell.cli.main import app
from open_workcell.robotics import (
    ALL_ACTUATOR_NAMES,
    CONVEYOR_DRIVE_ACTUATOR,
    JAM_SHOE_ACTUATOR,
    PHOTOEYE_SENSOR_NAMES,
    WORKPIECE_POOL_SIZE,
    WorkcellConfig,
    compile_workcell,
    is_photoeye_triggered,
    is_position_in_bin,
    workpiece_body_name,
)


def test_v2_workcell_compiles_with_all_named_sensors_and_clear_photoeyes() -> None:
    cfg = WorkcellConfig()
    _model, data = compile_workcell(cfg)

    for act_name in ALL_ACTUATOR_NAMES:
        assert data.actuator(act_name).ctrl.shape == (1,)
        assert data.sensor(f"afrc_{act_name}").data.shape == (1,)

    for pe_name in PHOTOEYE_SENSOR_NAMES:
        dist = float(data.sensor(pe_name).data[0])
        if pe_name == "pe_infeed":
            assert is_photoeye_triggered(dist)
        else:
            assert not is_photoeye_triggered(dist)

    assert data.sensor("accel_motor_mount").data.shape == (3,)
    for idx in range(WORKPIECE_POOL_SIZE):
        assert data.body(workpiece_body_name(idx)).xpos.shape == (3,)


def test_physical_jam_shoe_stalls_rollers_and_spikes_drive_torque() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)

    data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 25.0
    for _ in range(250):
        mujoco.mj_step(model, data)
    nominal_torque = abs(float(data.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0]))

    data.actuator(JAM_SHOE_ACTUATOR).ctrl[0] = 0.016
    peak_jam_torque = 0.0
    for _ in range(150):
        mujoco.mj_step(model, data)
        peak_jam_torque = max(
            peak_jam_torque,
            abs(float(data.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0])),
        )

    assert peak_jam_torque > nominal_torque * 2.5
    assert peak_jam_torque > 20.0


def test_is_position_in_bin_bounds() -> None:
    cfg = WorkcellConfig()
    inside = np.array([cfg.good_bin_xy[0], cfg.good_bin_xy[1], cfg.bin_floor_z + 0.025])
    outside = np.array([cfg.reject_bin_xy[0], cfg.reject_bin_xy[1], cfg.bin_floor_z + 0.025])
    assert is_position_in_bin(inside, cfg.good_bin_xy, cfg)
    assert not is_position_in_bin(outside, cfg.good_bin_xy, cfg)


def test_workcell_static_and_physics_audit_pass_and_cli_reports_both_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_report = run_static_audit()
    assert static_report.passed, static_report.to_dict()

    physics_report = run_physics_audit(stability_steps=600)
    assert physics_report.passed, physics_report.to_dict()
    assert len(physics_report.checks) == 9

    runner = CliRunner()
    res_json = runner.invoke(app, ["audit", "--static-only", "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["passed"] is True
    assert len(payload["checks"]) == 4

    res_human = runner.invoke(app, ["audit", "--static-only"])
    assert res_human.exit_code == 0, res_human.output
    assert "open-workcell audit: PASS" in res_human.output

    from open_workcell import audit as audit_pkg

    failed_report = AuditReport(
        passed=False,
        checks=(AuditCheck(name="synthetic_fail", passed=False, detail="forced failure"),),
    )
    monkeypatch.setattr(audit_pkg, "run_static_audit", lambda: failed_report)
    res_fail = runner.invoke(app, ["audit", "--static-only"])
    assert res_fail.exit_code == 1
    assert "open-workcell audit: FAIL" in res_fail.output
