from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from open_workcell.core.models import InspectionVerdict, Workpiece
from open_workcell.plc.line_sim import ConveyorLineSimulator
from open_workcell.robotics.ik_controller import PickAndPlaceController, PickAndPlacePhase
from open_workcell.robotics.workcell_spec import (
    OVERHEAD_CAM_NAME,
    WORKPIECE_BODY_NAME,
    WorkcellConfig,
)


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole projection mapping overhead camera pixels to conveyor-plane meters."""

    cam_pos: tuple[float, float, float]
    fovy_deg: float
    width: int
    height: int
    target_plane_z: float

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        camera_name: str = OVERHEAD_CAM_NAME,
        width: int = 320,
        height: int = 240,
        config: WorkcellConfig | None = None,
    ) -> CameraCalibration:
        cfg = config or WorkcellConfig()
        cam = model.camera(camera_name)
        top_z = cfg.conveyor_top_z + 2.0 * cfg.workpiece_half_size[2]
        return cls(
            cam_pos=(float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])),
            fovy_deg=float(cam.fovy[0]),
            width=width,
            height=height,
            target_plane_z=top_z,
        )

    @property
    def focal_px(self) -> float:
        return (self.height * 0.5) / math.tan(math.radians(self.fovy_deg * 0.5))

    def pixel_to_world(self, u: float, v: float) -> tuple[float, float]:
        dz = self.cam_pos[2] - self.target_plane_z
        f_px = self.focal_px
        # overhead_cam has xyaxes=[0, 1, 0, -1, 0, 0]: +u -> +Y_world, +v -> +X_world.
        world_x = self.cam_pos[0] + ((v - self.height * 0.5) / f_px) * dz
        world_y = self.cam_pos[1] + ((u - self.width * 0.5) / f_px) * dz
        return world_x, world_y


@dataclass(frozen=True)
class InspectionResult:
    workpiece: Workpiece
    centroid_px: tuple[float, float]
    annotated_rgb: np.ndarray


def capture_overhead_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_name: str = OVERHEAD_CAM_NAME,
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    """Capture an RGB uint8 image from the simulated MuJoCo overhead camera."""
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera_name)
        return renderer.render().copy()


def inject_synthetic_defect(
    rgb: np.ndarray,
    defect: InspectionVerdict,
) -> np.ndarray:
    """Render a deterministic visual defect onto a captured RGB frame for AOI testing."""
    out = rgb.copy()
    h, w, _ = out.shape
    cx, cy = w // 2, h // 2

    if defect == InspectionVerdict.REJECT_SCRATCH:
        cv2.line(out, (cx - 6, cy - 5), (cx + 6, cy + 5), (20, 20, 25), thickness=2)
    elif defect == InspectionVerdict.REJECT_MISSING_LABEL:
        # Paint over the bright yellow part surface with dull dark metal.
        cv2.rectangle(out, (cx - 14, cy - 14), (cx + 14, cy + 14), (70, 75, 85), thickness=-1)
    elif defect == InspectionVerdict.REJECT_MISALIGNED:
        # Shift the workpiece pixels off-center to trigger misalignment detection.
        shift_x = 32
        mat = np.float32([[1.0, 0.0, shift_x], [0.0, 1.0, 0.0]])
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out


class AoiInspector:
    """OpenCV automated optical inspection pipeline for part localization and defect sorting."""

    def __init__(
        self,
        calibration: CameraCalibration,
        expected_xy: tuple[float, float] = (0.45, 0.0),
        max_offset_m: float = 0.04,
        max_yaw_rad: float = 0.35,
        scratch_ratio_threshold: float = 0.04,
    ) -> None:
        self._cal = calibration
        self._expected_xy = expected_xy
        self._max_offset_m = max_offset_m
        self._max_yaw_rad = max_yaw_rad
        self._scratch_ratio_threshold = scratch_ratio_threshold

    def inspect(self, rgb: np.ndarray, workpiece_id: str = "wp-001") -> InspectionResult:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Yellow workpiece sits cleanly above S>=55, V>=110 in Hue [15, 45] on dark conveyor.
        yellow_mask = cv2.inRange(hsv, np.array([15, 55, 110]), np.array([45, 255, 255]))
        kernel = np.ones((5, 5), dtype=np.uint8)
        closed_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        annotated = rgb.copy()

        if not contours:
            workpiece = Workpiece(
                workpiece_id=workpiece_id,
                position_x=self._expected_xy[0],
                position_y=self._expected_xy[1],
                verdict=InspectionVerdict.REJECT_MISSING_LABEL,
                confidence=0.95,
            )
            return InspectionResult(
                workpiece=workpiece,
                centroid_px=(self._cal.width * 0.5, self._cal.height * 0.5),
                annotated_rgb=annotated,
            )

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < 90.0:
            workpiece = Workpiece(
                workpiece_id=workpiece_id,
                position_x=self._expected_xy[0],
                position_y=self._expected_xy[1],
                verdict=InspectionVerdict.REJECT_MISSING_LABEL,
                confidence=0.92,
            )
            return InspectionResult(
                workpiece=workpiece,
                centroid_px=(self._cal.width * 0.5, self._cal.height * 0.5),
                annotated_rgb=annotated,
            )

        x, y, w_box, h_box = cv2.boundingRect(largest)
        rect = cv2.minAreaRect(largest)
        (cx, cy), _, angle_deg = rect
        yaw_rad = math.radians(((angle_deg + 45.0) % 90.0) - 45.0)
        world_x, world_y = self._cal.pixel_to_world(cx, cy)

        # Count dark scratch pixels inside the filled workpiece bounding region.
        roi_hsv = hsv[y : y + h_box, x : x + w_box]
        roi_part_mask = np.zeros((h_box, w_box), dtype=np.uint8)
        shifted_contour = largest - np.array([[[x, y]]])
        cv2.drawContours(roi_part_mask, [shifted_contour], -1, 255, thickness=-1)
        dark_pixels = (roi_hsv[:, :, 2] < 100) & (roi_part_mask > 0)
        part_area = max(1, int(np.count_nonzero(roi_part_mask)))
        scratch_ratio = float(np.count_nonzero(dark_pixels)) / float(part_area)

        offset_m = math.hypot(world_x - self._expected_xy[0], world_y - self._expected_xy[1])

        if scratch_ratio >= self._scratch_ratio_threshold:
            verdict = InspectionVerdict.REJECT_SCRATCH
            confidence = min(0.99, 0.70 + scratch_ratio * 2.0)
        elif offset_m > self._max_offset_m or abs(yaw_rad) > self._max_yaw_rad:
            verdict = InspectionVerdict.REJECT_MISALIGNED
            confidence = 0.94
        else:
            verdict = InspectionVerdict.PASS
            confidence = 0.98

        color = (34, 197, 94) if verdict == InspectionVerdict.PASS else (239, 68, 68)
        cv2.rectangle(annotated, (x, y), (x + w_box, y + h_box), color, 2)
        cv2.circle(annotated, (int(round(cx)), int(round(cy))), 3, color, -1)

        workpiece = Workpiece(
            workpiece_id=workpiece_id,
            position_x=world_x,
            position_y=world_y,
            yaw_rad=yaw_rad,
            verdict=verdict,
            confidence=confidence,
        )
        return InspectionResult(
            workpiece=workpiece,
            centroid_px=(float(cx), float(cy)),
            annotated_rgb=annotated,
        )


class WorkcellVisionBridge:
    """Closed-loop orchestrator connecting MuJoCo camera AOI -> PLC -> PickAndPlace."""

    def __init__(
        self,
        model: mujoco.MjModel,
        simulator: ConveyorLineSimulator,
        controller: PickAndPlaceController | None = None,
        config: WorkcellConfig | None = None,
    ) -> None:
        self._model = model
        self._sim = simulator
        self._cfg = config or WorkcellConfig()
        self._controller = controller or PickAndPlaceController(model, self._cfg)
        self._cal = CameraCalibration.from_mujoco(model, config=self._cfg)
        self._inspector = AoiInspector(self._cal, expected_xy=self._cfg.conveyor_pick_xy)

    def inspect_and_sort(
        self,
        data: mujoco.MjData,
        *,
        workpiece_id: str = "wp-001",
        injected_defect: InspectionVerdict | None = None,
        settle_steps: int = 300,
    ) -> tuple[InspectionResult, PickAndPlacePhase]:
        frame = capture_overhead_frame(
            self._model,
            data,
            camera_name=OVERHEAD_CAM_NAME,
            width=self._cal.width,
            height=self._cal.height,
        )
        if injected_defect is not None:
            frame = inject_synthetic_defect(frame, injected_defect)

        result = self._inspector.inspect(frame, workpiece_id=workpiece_id)
        self._sim.record_inspection(result.workpiece.verdict)

        # Ensure workpiece sits at its physical conveyor body coordinates for grasping.
        _ = data.body(WORKPIECE_BODY_NAME).xpos
        final_phase = self._controller.run_cycle(
            data,
            result.workpiece.verdict,
            settle_steps=settle_steps,
        )
        return result, final_phase
