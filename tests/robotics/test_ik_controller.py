import mujoco
import numpy as np
import pytest

from open_workcell.core.models import InspectionVerdict
from open_workcell.robotics import (
    ARM_JOINT_NAMES,
    CONVEYOR_PICK_SITE_NAME,
    EE_SITE_NAME,
    GOOD_BIN_SITE_NAME,
    REJECT_BIN_SITE_NAME,
    TOP_DOWN_ROTATION,
    WORKPIECE_BODY_NAME,
    WORKPIECE_JOINT_NAME,
    DampedLeastSquaresIK,
    PickAndPlaceController,
    PickAndPlacePhase,
    WorkcellConfig,
    compile_workcell,
    is_position_in_bin,
    resolve_bin_site,
)


@pytest.mark.parametrize(
    "site_name",
    [CONVEYOR_PICK_SITE_NAME, GOOD_BIN_SITE_NAME, REJECT_BIN_SITE_NAME],
)
def test_jacobian_ik_reaches_target_site_within_5mm(site_name: str) -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    solver = DampedLeastSquaresIK(model)
    target_pos = data.site(site_name).xpos.copy()

    result = solver.solve(
        target_pos,
        target_mat=TOP_DOWN_ROTATION,
        q_init=np.array(cfg.home_qpos, dtype=np.float64),
    )

    assert result.converged
    assert result.pos_err_m <= 0.005

    for name, q_val in zip(ARM_JOINT_NAMES, result.qpos, strict=True):
        lo, hi = model.joint(name).range
        assert lo - 1e-9 <= q_val <= hi + 1e-9
        data.joint(name).qpos[0] = q_val
        data.actuator(name).ctrl[0] = q_val
    mujoco.mj_forward(model, data)

    kinematic_err = float(np.linalg.norm(data.site(EE_SITE_NAME).xpos - target_pos))
    assert kinematic_err <= 0.005

    for _ in range(300):
        mujoco.mj_step(model, data)

    settled_err = float(np.linalg.norm(data.site(EE_SITE_NAME).xpos - target_pos))
    assert settled_err <= 0.005


def test_verdict_routing_maps_pass_and_reject_verdicts() -> None:
    assert resolve_bin_site(InspectionVerdict.PASS) == GOOD_BIN_SITE_NAME
    assert resolve_bin_site(InspectionVerdict.REJECT_SCRATCH) == REJECT_BIN_SITE_NAME
    assert resolve_bin_site(InspectionVerdict.REJECT_MISALIGNED) == REJECT_BIN_SITE_NAME
    assert resolve_bin_site(InspectionVerdict.REJECT_MISSING_LABEL) == REJECT_BIN_SITE_NAME
    with pytest.raises(ValueError, match="PENDING"):
        resolve_bin_site(InspectionVerdict.PENDING)


@pytest.mark.parametrize(
    ("verdict", "expected_bin_xy", "other_bin_xy"),
    [
        (
            InspectionVerdict.PASS,
            WorkcellConfig().good_bin_xy,
            WorkcellConfig().reject_bin_xy,
        ),
        (
            InspectionVerdict.REJECT_SCRATCH,
            WorkcellConfig().reject_bin_xy,
            WorkcellConfig().good_bin_xy,
        ),
    ],
)
def test_pick_and_place_rollout_delivers_workpiece_to_target_bin(
    verdict: InspectionVerdict,
    expected_bin_xy: tuple[float, float],
    other_bin_xy: tuple[float, float],
) -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)

    for _ in range(100):
        mujoco.mj_step(model, data)

    controller = PickAndPlaceController(model, cfg)
    assert controller.phase == PickAndPlacePhase.IDLE

    final_phase = controller.run_cycle(data, verdict, settle_steps=300)
    assert final_phase == PickAndPlacePhase.DONE
    assert controller.phase_history == [
        PickAndPlacePhase.IDLE,
        PickAndPlacePhase.APPROACH_PICK,
        PickAndPlacePhase.DESCEND_PICK,
        PickAndPlacePhase.CLOSE_GRIP,
        PickAndPlacePhase.LIFT,
        PickAndPlacePhase.TRANSIT_PLACE,
        PickAndPlacePhase.DESCEND_PLACE,
        PickAndPlacePhase.OPEN_GRIP,
        PickAndPlacePhase.RETRACT,
        PickAndPlacePhase.DONE,
    ]

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))

    wp_pos = data.body(WORKPIECE_BODY_NAME).xpos.copy()
    assert is_position_in_bin(wp_pos, expected_bin_xy, cfg), (
        f"Workpiece at {wp_pos.tolist()} did not settle in expected bin {expected_bin_xy}"
    )
    assert not is_position_in_bin(wp_pos, other_bin_xy, cfg)

    expected_floor_z = cfg.bin_floor_z + cfg.workpiece_half_size[2]
    assert wp_pos[2] == pytest.approx(expected_floor_z, abs=0.004)
    assert np.linalg.norm(data.joint(WORKPIECE_JOINT_NAME).qvel) < 0.02
