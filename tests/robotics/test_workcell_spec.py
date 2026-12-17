import mujoco
import numpy as np
import pytest

from open_workcell.robotics.workcell_spec import (
    ALL_ACTUATOR_NAMES,
    ARM_JOINT_NAMES,
    CONVEYOR_PICK_SITE_NAME,
    EE_SITE_NAME,
    GOOD_BIN_BODY_NAME,
    GOOD_BIN_SITE_NAME,
    GRIPPER_JOINT_NAMES,
    OVERHEAD_CAM_NAME,
    REJECT_BIN_BODY_NAME,
    REJECT_BIN_SITE_NAME,
    WORKPIECE_BODY_NAME,
    WorkcellConfig,
    build_workcell_spec,
    compile_workcell,
    is_position_in_bin,
)


def test_workcell_spec_compiles_with_required_elements_and_physics_options() -> None:
    cfg = WorkcellConfig()
    spec = build_workcell_spec(cfg)
    model = spec.compile()

    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert model.opt.timestep == pytest.approx(cfg.timestep)

    for j_name in (*ARM_JOINT_NAMES, *GRIPPER_JOINT_NAMES):
        assert model.joint(j_name).name == j_name

    for act_name in ALL_ACTUATOR_NAMES:
        assert model.actuator(act_name).name == act_name

    for site_name in (
        EE_SITE_NAME,
        CONVEYOR_PICK_SITE_NAME,
        GOOD_BIN_SITE_NAME,
        REJECT_BIN_SITE_NAME,
    ):
        assert model.site(site_name).name == site_name

    for body_name in (GOOD_BIN_BODY_NAME, REJECT_BIN_BODY_NAME, WORKPIECE_BODY_NAME):
        assert model.body(body_name).name == body_name

    assert model.camera(OVERHEAD_CAM_NAME).name == OVERHEAD_CAM_NAME
    assert model.geom(f"{WORKPIECE_BODY_NAME}_col").condim == 4


def test_workcell_is_stable_and_workpiece_settles_on_conveyor() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)

    for _ in range(500):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert np.all(np.isfinite(data.qacc))

    wp_pos = data.body(WORKPIECE_BODY_NAME).xpos.copy()
    expected_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2]
    assert wp_pos[0] == pytest.approx(cfg.conveyor_pick_xy[0], abs=0.002)
    assert wp_pos[1] == pytest.approx(cfg.conveyor_pick_xy[1], abs=0.002)
    assert wp_pos[2] == pytest.approx(expected_z, abs=0.002)

    wp_vel = data.joint("workpiece_0_free").qvel.copy()
    assert np.linalg.norm(wp_vel) < 0.01

    ee_pos = data.site(EE_SITE_NAME).xpos.copy()
    assert ee_pos[2] > expected_z + 0.10


def test_is_position_in_bin_checks_cavity_bounds() -> None:
    cfg = WorkcellConfig()
    inside_good = np.array([cfg.good_bin_xy[0], cfg.good_bin_xy[1], cfg.bin_floor_z + 0.025])
    outside_high = np.array([cfg.good_bin_xy[0], cfg.good_bin_xy[1], cfg.bin_floor_z + 0.25])
    outside_side = np.array(
        [cfg.good_bin_xy[0] + 0.20, cfg.good_bin_xy[1], cfg.bin_floor_z + 0.025]
    )

    assert is_position_in_bin(inside_good, cfg.good_bin_xy, cfg) is True
    assert is_position_in_bin(outside_high, cfg.good_bin_xy, cfg) is False
    assert is_position_in_bin(outside_side, cfg.good_bin_xy, cfg) is False
    assert is_position_in_bin(inside_good, cfg.reject_bin_xy, cfg) is False
