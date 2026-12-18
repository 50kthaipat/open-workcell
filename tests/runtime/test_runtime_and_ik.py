from __future__ import annotations

import time
from collections.abc import Callable

import mujoco
import numpy as np
import pytest

from open_workcell.core.models import ActuatorCommandFrame, InspectionVerdict
from open_workcell.robotics.controller import (
    TOP_DOWN_ROTATION,
    DampedLeastSquaresIK,
    PickAndPlaceController,
    PickAndPlacePhase,
)
from open_workcell.robotics.spec import (
    CONVEYOR_DRIVE_JOINT,
    CONVEYOR_PICK_SITE_NAME,
    GOOD_BIN_SITE_NAME,
    REJECT_BIN_SITE_NAME,
    WorkcellConfig,
    compile_workcell,
    is_position_in_bin,
    workpiece_body_name,
    workpiece_joint_name,
)
from open_workcell.runtime import MotorPhysicsConfig, PhysicsPlant
from open_workcell.studio import (
    InjectFaultEvent,
    SetConveyorSpeedEvent,
    TriggerEstopEvent,
    WorkcellSimPlugin,
    WorkcellViewerPlugin,
)


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Condition did not become true before timeout")


@pytest.mark.parametrize(
    "site_name",
    [CONVEYOR_PICK_SITE_NAME, GOOD_BIN_SITE_NAME, REJECT_BIN_SITE_NAME],
)
def test_dls_ik_reaches_v2_workcell_sites_within_5mm(site_name: str) -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    solver = DampedLeastSquaresIK(model)
    target = np.asarray(data.site(site_name).xpos, dtype=np.float64).copy()
    res = solver.solve(
        target,
        target_mat=TOP_DOWN_ROTATION,
        q_init=np.array(cfg.home_qpos, dtype=np.float64),
    )
    assert res.converged
    assert res.pos_err_m <= 0.005


def test_pick_and_place_rollout_delivers_workpiece_into_good_bin() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    expected_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
    data.joint(workpiece_joint_name(0)).qpos[:] = [
        cfg.conveyor_x,
        cfg.conveyor_pick_y,
        expected_z,
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    mujoco.mj_forward(model, data)
    for _ in range(80):
        mujoco.mj_step(model, data)

    ctrl = PickAndPlaceController(model, cfg)
    ctrl.start(data, InspectionVerdict.PASS, workpiece_index=0)
    for _ in range(2500):
        phase = ctrl.apply_to_data(data)
        mujoco.mj_step(model, data)
        if phase == PickAndPlacePhase.DONE:
            break
    for _ in range(250):
        ctrl.apply_to_data(data)
        mujoco.mj_step(model, data)

    wp_pos = np.asarray(data.body(workpiece_body_name(0)).xpos, dtype=np.float64)
    assert ctrl.phase == PickAndPlacePhase.DONE
    assert is_position_in_bin(wp_pos, cfg.good_bin_xy, cfg)
    assert float(data.sensor("touch_good_bin_floor").data[0]) > 0.5


def test_physics_plant_motor_physics_jam_spike_sto_brakes_and_bumpless_reenergize() -> None:
    cfg = WorkcellConfig()
    plant = PhysicsPlant(
        config=cfg,
        motor_config=MotorPhysicsConfig(thermal_scale=20.0),
    )
    idle_reset = plant.reset()
    assert idle_reset.motor_vibration_mms == 0.0
    assert idle_reset.motor_current_a == 0.0

    run_cmd = ActuatorCommandFrame(
        torque_enable=True,
        engage_brakes=False,
        conveyor_omega_rads=25.0,
        arm_target_rad=cfg.home_qpos,
        gripper_target_m=(cfg.gripper_open_pos, cfg.gripper_open_pos),
    )
    nominal = plant.step_n(250, run_cmd)
    assert nominal.belt_speed_mps > 0.35
    assert nominal.motor_current_a > 1.0
    assert nominal.motor_vibration_mms > 0.05

    # Engage physical jam shoe -> current spikes and RC thermal model heats motor.
    plant.set_physical_jam(True)
    jammed = plant.step_n(250, run_cmd)
    assert jammed.motor_current_a > nominal.motor_current_a * 2.0
    assert jammed.motor_temp_c > nominal.motor_temp_c

    # Physical STO without brakes first, then toggle brakes ON during active STO.
    plant.set_physical_jam(False)
    sto_unbraked = ActuatorCommandFrame(
        torque_enable=False,
        engage_brakes=False,
        conveyor_omega_rads=25.0,
        arm_target_rad=cfg.home_qpos,
        gripper_target_m=(cfg.gripper_open_pos, cfg.gripper_open_pos),
    )
    plant.step_once(sto_unbraked)
    assert not plant.safety_gate.torque_enabled
    assert not plant.safety_gate.brakes_engaged

    sto_braked = ActuatorCommandFrame(
        torque_enable=False,
        engage_brakes=True,
        conveyor_omega_rads=25.0,
        arm_target_rad=cfg.home_qpos,
        gripper_target_m=(cfg.gripper_open_pos, cfg.gripper_open_pos),
    )
    stopped = plant.step_n(120, sto_braked)
    drive_dof = int(plant.model.joint(CONVEYOR_DRIVE_JOINT).dofadr[0])
    assert plant.safety_gate.brakes_engaged
    assert float(plant.model.dof_damping[drive_dof]) > 3.0
    assert stopped.motor_current_a == 0.0
    assert stopped.belt_speed_mps < 0.02

    # First tick after STO latches live qpos (bumpless re-energize) instead of jumping to target.
    shifted_target = (0.8, *cfg.home_qpos[1:])
    jump_cmd = ActuatorCommandFrame(
        torque_enable=True,
        engage_brakes=False,
        conveyor_omega_rads=25.0,
        arm_target_rad=shifted_target,
        gripper_target_m=(cfg.gripper_open_pos, cfg.gripper_open_pos),
    )
    plant.step_once(jump_cmd)
    assert plant.safety_gate.torque_enabled
    assert abs(float(plant.data.actuator("shoulder_pan").ctrl[0]) - 0.0) < 0.05

    # Reset from STO restores SafetyGate cleanly.
    plant.step_once(sto_braked)
    plant.reset()
    assert plant.safety_gate.torque_enabled
    assert not plant.safety_gate.brakes_engaged
    assert float(plant.model.dof_damping[drive_dof]) == pytest.approx(0.15)


def test_physics_plant_background_loop_and_studio_plugin_lifecycle() -> None:
    sim_plugin = WorkcellSimPlugin()
    viewer_plugin = WorkcellViewerPlugin()

    sim_plugin.on_set_speed(SetConveyorSpeedEvent(speed_mps=0.40))
    sim_plugin.plant.start_background(rt_factor=5.0)
    try:
        _wait_until(lambda: sim_plugin.build_snapshot().belt_speed_mps > 0.15)
        snap = sim_plugin.build_snapshot()
        viewer_plugin.on_telemetry(snap)
        assert viewer_plugin.latest is not None
        assert viewer_plugin.latest.sim_time_s > 0.02

        sim_plugin.on_inject_fault(InjectFaultEvent(jam_active=True))
        sim_plugin.on_trigger_estop(TriggerEstopEvent(active=True))
        _wait_until(lambda: sim_plugin.build_snapshot().torque_enabled is False)
    finally:
        sim_plugin.plant.stop_background()

    # Verify external model binding (Studio PostModelEvent / PreStep / PostStep lifecycle).
    ext_model, ext_data = compile_workcell(sim_plugin.cfg)
    sim_plugin.plant.bind_external_model(ext_model, ext_data)
    sim_plugin.on_trigger_estop(TriggerEstopEvent(active=False))
    sim_plugin.on_set_speed(SetConveyorSpeedEvent(speed_mps=0.40))
    for _ in range(120):
        sim_plugin.plant.prepare_step()
        mujoco.mj_step(ext_model, ext_data)
        sim_plugin.plant.observe_post_step()
    assert sim_plugin.build_snapshot().belt_speed_mps > 0.25
