from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from open_workcell.core.models import InspectionVerdict, LineState
from open_workcell.plc.line_sim import ConveyorLineSimulator
from open_workcell.robotics import (
    WORKPIECE_BODY_NAME,
    WORKPIECE_JOINT_NAME,
    PickAndPlacePhase,
    WorkcellConfig,
    compile_workcell,
    is_position_in_bin,
)
from open_workcell.vision import (
    AoiInspector,
    CameraCalibration,
    WorkcellVisionBridge,
    capture_overhead_frame,
    inject_synthetic_defect,
)


def test_camera_localization_matches_physical_workpiece_position() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)

    # Offset workpiece slightly on the conveyor and let it settle.
    data.joint(WORKPIECE_JOINT_NAME).qpos[0] = cfg.conveyor_pick_xy[0] + 0.025
    data.joint(WORKPIECE_JOINT_NAME).qpos[1] = cfg.conveyor_pick_xy[1] - 0.020
    mujoco.mj_forward(model, data)
    for _ in range(80):
        mujoco.mj_step(model, data)

    cal = CameraCalibration.from_mujoco(model, config=cfg)
    inspector = AoiInspector(cal, expected_xy=cfg.conveyor_pick_xy)
    frame = capture_overhead_frame(model, data, width=cal.width, height=cal.height)
    res = inspector.inspect(frame, workpiece_id="wp-offset")

    true_pos = data.body(WORKPIECE_BODY_NAME).xpos
    err_m = math.hypot(
        res.workpiece.position_x - float(true_pos[0]),
        res.workpiece.position_y - float(true_pos[1]),
    )
    assert err_m <= 0.008
    assert res.workpiece.verdict == InspectionVerdict.PASS


@pytest.mark.parametrize(
    "defect",
    [
        InspectionVerdict.REJECT_SCRATCH,
        InspectionVerdict.REJECT_MISSING_LABEL,
        InspectionVerdict.REJECT_MISALIGNED,
    ],
)
def test_aoi_inspector_detects_each_defect_class(defect: InspectionVerdict) -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    for _ in range(50):
        mujoco.mj_step(model, data)

    cal = CameraCalibration.from_mujoco(model, config=cfg)
    inspector = AoiInspector(cal, expected_xy=cfg.conveyor_pick_xy)
    nominal_frame = capture_overhead_frame(model, data, width=cal.width, height=cal.height)
    corrupted = inject_synthetic_defect(nominal_frame, defect)

    res = inspector.inspect(corrupted, workpiece_id="wp-defect")
    assert res.workpiece.verdict == defect


@pytest.mark.parametrize(
    ("injected_defect", "expected_verdict", "expected_bin_xy"),
    [
        (None, InspectionVerdict.PASS, WorkcellConfig().good_bin_xy),
        (
            InspectionVerdict.REJECT_SCRATCH,
            InspectionVerdict.REJECT_SCRATCH,
            WorkcellConfig().reject_bin_xy,
        ),
    ],
)
def test_closed_loop_vision_plc_and_robot_sorting(
    injected_defect: InspectionVerdict | None,
    expected_verdict: InspectionVerdict,
    expected_bin_xy: tuple[float, float],
) -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    for _ in range(80):
        mujoco.mj_step(model, data)

    sim = ConveyorLineSimulator(initial_state=LineState.AUTO_RUN)
    bridge = WorkcellVisionBridge(model, sim, config=cfg)
    inspection, phase = bridge.inspect_and_sort(
        data,
        workpiece_id="wp-loop",
        injected_defect=injected_defect,
    )

    assert phase == PickAndPlacePhase.DONE
    assert inspection.workpiece.verdict == expected_verdict
    snap = sim.snapshot()
    assert snap.total_parts == 1
    if expected_verdict == InspectionVerdict.PASS:
        assert snap.good_parts == 1
        assert snap.rejected_parts == 0
        assert not snap.diverter_active
    else:
        assert snap.good_parts == 0
        assert snap.rejected_parts == 1
        assert snap.diverter_active

    wp_pos = data.body(WORKPIECE_BODY_NAME).xpos.copy()
    assert np.all(np.isfinite(wp_pos))
    assert is_position_in_bin(wp_pos, expected_bin_xy, cfg)
