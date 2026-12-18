from __future__ import annotations

import math

import mujoco
import numpy as np

from open_workcell.core.models import InspectionVerdict
from open_workcell.robotics.spec import WorkcellConfig, compile_workcell, workpiece_joint_name
from open_workcell.vision import (
    AoiConfig,
    WorkcellAoiInspector,
    apply_workpiece_defect_appearance,
)


def _place_workpiece_at_aoi(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: WorkcellConfig,
    *,
    x: float,
    y: float,
    yaw_rad: float = 0.0,
) -> None:
    z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
    half = 0.5 * yaw_rad
    data.joint(workpiece_joint_name(0)).qpos[:] = [
        x,
        y,
        z,
        math.cos(half),
        0.0,
        0.0,
        math.sin(half),
    ]
    mujoco.mj_forward(model, data)


def test_overhead_aoi_pinhole_localization_under_3mm_and_all_defect_classes() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    inspector = WorkcellAoiInspector(cfg, AoiConfig(width=320, height=240))

    try:
        # 1. Nominal PASS at exact AOI center and off-center -> localization error < 3 mm.
        for dx, dy in ((0.0, 0.0), (0.018, 0.035), (-0.015, -0.04)):
            tx = cfg.conveyor_x + dx
            ty = cfg.conveyor_aoi_y + dy
            _place_workpiece_at_aoi(model, data, cfg, x=tx, y=ty, yaw_rad=0.0)
            apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.PASS)
            det, rgb = inspector.inspect_live(model, data, belt_moving=False)
            assert det.found is True
            assert det.verdict == InspectionVerdict.PASS
            assert det.world_xy is not None
            err_mm = math.hypot(det.world_xy[0] - tx, det.world_xy[1] - ty) * 1000.0
            assert err_mm < 3.0, f"Pinhole localization error {err_mm:.2f} mm >= 3.0 mm"
            annotated = inspector.annotate_frame(rgb, det)
            assert annotated.shape == rgb.shape

        # 2. REJECT_MISALIGNED from physical 28-deg rotation rendered by MuJoCo.
        _place_workpiece_at_aoi(model, data, cfg, x=cfg.conveyor_x, y=cfg.conveyor_aoi_y)
        apply_workpiece_defect_appearance(
            model, data, 0, InspectionVerdict.REJECT_MISALIGNED, yaw_rad=math.radians(28.0)
        )
        det_mis, _ = inspector.inspect_live(model, data, belt_moving=False)
        assert det_mis.found is True
        assert det_mis.verdict == InspectionVerdict.REJECT_MISALIGNED
        assert abs(det_mis.yaw_deg) > 15.0

        # 3. REJECT_SCRATCH from real red surface defect rendered by MuJoCo.
        _place_workpiece_at_aoi(model, data, cfg, x=cfg.conveyor_x, y=cfg.conveyor_aoi_y)
        apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.REJECT_SCRATCH)
        det_scr, _ = inspector.inspect_live(model, data, belt_moving=False)
        assert det_scr.found is True
        assert det_scr.verdict == InspectionVerdict.REJECT_SCRATCH

        # 4. REJECT_MISSING_LABEL from uncoated pale/white box rendered by MuJoCo.
        _place_workpiece_at_aoi(model, data, cfg, x=cfg.conveyor_x, y=cfg.conveyor_aoi_y)
        apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.REJECT_MISSING_LABEL)
        det_lbl, rgb_lbl = inspector.inspect_live(model, data, belt_moving=False)
        assert det_lbl.found is True
        assert det_lbl.verdict == InspectionVerdict.REJECT_MISSING_LABEL
        assert inspector.annotate_frame(rgb_lbl, det_lbl).shape == rgb_lbl.shape

        # 5. Empty AOI zone returns found=False cleanly.
        _place_workpiece_at_aoi(model, data, cfg, x=-1.5, y=-0.6)
        det_empty, rgb_empty = inspector.inspect_live(model, data, belt_moving=False)
        assert det_empty.found is False
        assert inspector.annotate_frame(rgb_empty, det_empty).shape == rgb_empty.shape
    finally:
        inspector.close()


def test_camera_freeze_watchdog_detects_stuck_frames_while_belt_moves() -> None:
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    inspector = WorkcellAoiInspector(cfg, AoiConfig(freeze_frame_limit=4))
    try:
        frozen_rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
        for idx in range(3):
            det = inspector.inspect_frame(frozen_rgb, model, data, belt_moving=True)
            assert det.camera_frozen is False, f"Triggered prematurely at frame {idx + 1}"

        det_frozen = inspector.inspect_frame(frozen_rgb, model, data, belt_moving=True)
        assert det_frozen.camera_frozen is True
        assert det_frozen.reason == "camera_freeze_detected"
        assert inspector.annotate_frame(frozen_rgb, det_frozen).shape == frozen_rgb.shape

        # Stopping the belt resets watchdog cleanly.
        det_stopped = inspector.inspect_frame(frozen_rgb, model, data, belt_moving=False)
        assert det_stopped.camera_frozen is False
    finally:
        inspector.close()
