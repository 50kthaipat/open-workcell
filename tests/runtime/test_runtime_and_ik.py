from __future__ import annotations

import time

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


def test_physics_plant_motor_physics_jam_spike_and_estop_sto() -> None:
    cfg = WorkcellConfig()
    plant = PhysicsPlant(
        config=cfg,
        motor_config=MotorPhysicsConfig(thermal_scale=20.0),
    )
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

    # Physical E-STOP cuts actuator forcerange to [0, 0] and brakes the conveyor rapidly.
    estop_cmd = ActuatorCommandFrame(
        torque_enable=False,
        engage_brakes=True,
        conveyor_omega_rads=25.0,
        arm_target_rad=cfg.home_qpos,
        gripper_target_m=(cfg.gripper_open_pos, cfg.gripper_open_pos),
    )
    plant.set_physical_jam(False)
    stopped = plant.step_n(120, estop_cmd)
    assert not plant.safety_gate.torque_enabled
    assert stopped.motor_current_a == 0.0
    assert stopped.belt_speed_mps < 0.02

    # Re-energizing restores nominal forcerange and accelerates cleanly again.
    restarted = plant.step_n(200, run_cmd)
    assert plant.safety_gate.torque_enabled
    assert restarted.belt_speed_mps > 0.35


def test_physics_plant_background_loop_and_studio_plugin_bridge() -> None:
    sim_plugin = WorkcellSimPlugin()
    viewer_plugin = WorkcellViewerPlugin()

    sim_plugin.on_set_speed(SetConveyorSpeedEvent(speed_mps=0.40))
    sim_plugin.plant.start_background(rt_factor=5.0)
    try:
        time.sleep(0.15)
        snap = sim_plugin.build_snapshot()
        viewer_plugin.on_telemetry(snap)
        assert viewer_plugin.latest is not None
        assert viewer_plugin.latest.sim_time_s > 0.05
        assert viewer_plugin.latest.belt_speed_mps > 0.1

        sim_plugin.on_inject_fault(InjectFaultEvent(jam_active=True))
        sim_plugin.on_trigger_estop(TriggerEstopEvent(active=True))
        time.sleep(0.12)
        estop_snap = sim_plugin.build_snapshot()
        assert estop_snap.torque_enabled is False
    finally:
        sim_plugin.plant.stop_background()
