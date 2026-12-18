from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import TracebackType

import cv2
import mujoco
import numpy as np
from numpy.typing import NDArray

from open_workcell.core.models import InspectionVerdict
from open_workcell.robotics.spec import (
    OVERHEAD_CAM_NAME,
    WorkcellConfig,
    workpiece_body_name,
    workpiece_joint_name,
)

# Distinct visual appearances for MuJoCo workpieces so OpenCV AOI inspects real rendered pixels.
RGBA_NOMINAL_YELLOW = (0.92, 0.82, 0.24, 1.0)
RGBA_DEFECT_SCRATCH_RED = (0.86, 0.16, 0.16, 1.0)
RGBA_DEFECT_MISSING_LABEL_BLUE = (0.05, 0.22, 0.82, 1.0)


@dataclass(frozen=True, slots=True)
class AoiConfig:
    width: int = 320
    height: int = 240
    camera_name: str = OVERHEAD_CAM_NAME
    misalign_deg_threshold: float = 12.0
    min_contour_area_px: float = 120.0
    freeze_frame_limit: int = 5
    roi_half_x_m: float = 0.058
    roi_half_y_m: float = 0.16
    min_pass_yellow_ratio: float = 0.50


@dataclass(frozen=True, slots=True)
class PinholeCamera:
    pos: NDArray[np.float64]
    xmat: NDArray[np.float64]
    f_px: float
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class AoiDetection:
    found: bool
    world_xy: tuple[float, float] | None = None
    yaw_deg: float = 0.0
    verdict: InspectionVerdict = InspectionVerdict.PENDING
    confidence: float = 0.0
    bbox_px: tuple[int, int, int, int] | None = None
    camera_frozen: bool = False
    reason: str = "no_workpiece"


class CameraFreezeWatchdog:
    """Detects stuck camera streams by hashing consecutive frames while motion is expected."""

    def __init__(self, limit: int = 5) -> None:
        self._limit = max(2, int(limit))
        self._last_digest: bytes | None = None
        self._identical_count = 0

    @property
    def identical_count(self) -> int:
        return self._identical_count

    def reset(self) -> None:
        self._last_digest = None
        self._identical_count = 0

    def observe(self, rgb: NDArray[np.uint8], *, active: bool = True) -> bool:
        """Return True if the stream has emitted >= limit identical frames while active."""
        if not active:
            self.reset()
            return False
        if rgb.size == 0 or rgb.ndim < 2:
            return True
        small = cv2.resize(rgb, (64, 48), interpolation=cv2.INTER_AREA)
        digest = hashlib.blake2b(small.tobytes(), digest_size=16).digest()
        if digest == self._last_digest:
            self._identical_count += 1
        else:
            self._last_digest = digest
            self._identical_count = 1
        return self._identical_count >= self._limit


def apply_workpiece_defect_appearance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    workpiece_idx: int,
    verdict: InspectionVerdict,
    *,
    yaw_rad: float = 0.0,
) -> None:
    """Configure a real MuJoCo workpiece's visual material and yaw for AOI inspection."""
    geom_name = f"{workpiece_body_name(workpiece_idx)}_visual"
    if verdict == InspectionVerdict.REJECT_SCRATCH:
        rgba = RGBA_DEFECT_SCRATCH_RED
    elif verdict == InspectionVerdict.REJECT_MISSING_LABEL:
        rgba = RGBA_DEFECT_MISSING_LABEL_BLUE
    else:
        rgba = RGBA_NOMINAL_YELLOW
    model.geom(geom_name).rgba[:] = rgba

    effective_yaw = yaw_rad
    if verdict == InspectionVerdict.REJECT_MISALIGNED and abs(effective_yaw) < math.radians(18.0):
        effective_yaw = math.radians(28.0)

    qpos = data.joint(workpiece_joint_name(workpiece_idx)).qpos
    half = 0.5 * effective_yaw
    qpos[3:] = [math.cos(half), 0.0, 0.0, math.sin(half)]
    mujoco.mj_forward(model, data)


def build_pinhole_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_name: str,
    width: int,
    height: int,
) -> PinholeCamera:
    cam_pos = np.asarray(data.cam(camera_name).xpos, dtype=np.float64).reshape(3)
    cam_xmat = np.asarray(data.cam(camera_name).xmat, dtype=np.float64).reshape(3, 3)
    fovy_deg = float(model.cam(camera_name).fovy[0])
    f_px = (0.5 * height) / math.tan(math.radians(fovy_deg) * 0.5)
    return PinholeCamera(pos=cam_pos, xmat=cam_xmat, f_px=f_px, width=width, height=height)


def project_world_to_pixel(
    world_pt: NDArray[np.float64],
    cam: PinholeCamera,
) -> tuple[float, float]:
    """Project a 3D world point onto image pixel coordinates (u, v)."""
    p_cam = cam.xmat.T @ (world_pt - cam.pos)
    z_fwd = max(1e-6, -float(p_cam[2]))
    u = (cam.width - 1) * 0.5 + (float(p_cam[0]) / z_fwd) * cam.f_px
    v = (cam.height - 1) * 0.5 - (float(p_cam[1]) / z_fwd) * cam.f_px
    return u, v


def unproject_pixel_to_plane_z(
    u: float,
    v: float,
    plane_z: float,
    cam: PinholeCamera,
) -> tuple[float, float]:
    """Intersect camera pinhole ray at pixel (u, v) with horizontal plane Z = plane_z."""
    rx = (u - (cam.width - 1) * 0.5) / cam.f_px
    ry = ((cam.height - 1) * 0.5 - v) / cam.f_px
    ray_world = cam.xmat @ np.array([rx, ry, -1.0], dtype=np.float64)
    dz = float(ray_world[2])
    if abs(dz) < 1e-6:
        return float(cam.pos[0]), float(cam.pos[1])
    t = (plane_z - float(cam.pos[2])) / dz
    hit = cam.pos + t * ray_world
    return float(hit[0]), float(hit[1])


def _normalize_box_yaw_deg(angle_deg: float) -> float:
    """Wrap cv2.minAreaRect angle into [-45, +45] deg relative to belt axes."""
    wrapped = ((angle_deg + 45.0) % 90.0) - 45.0
    return float(wrapped)


class WorkcellAoiInspector:
    """Offscreen MuJoCo overhead RGB renderer + OpenCV pinhole localizer & AOI defect classifier."""

    def __init__(
        self,
        workcell_cfg: WorkcellConfig | None = None,
        aoi_cfg: AoiConfig | None = None,
    ) -> None:
        self._wcfg = workcell_cfg or WorkcellConfig()
        self._cfg = aoi_cfg or AoiConfig()
        self._watchdog = CameraFreezeWatchdog(limit=self._cfg.freeze_frame_limit)
        self._renderer: mujoco.Renderer | None = None
        self._renderer_model: mujoco.MjModel | None = None
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[3] = 0
        self._scene_opt.geomgroup[4] = 0
        self._scene_opt.sitegroup[:] = 0
        self._scene_opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

    def __enter__(self) -> WorkcellAoiInspector:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def watchdog(self) -> CameraFreezeWatchdog:
        return self._watchdog

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_model = None

    def _ensure_renderer(self, model: mujoco.MjModel) -> mujoco.Renderer:
        if self._renderer is None or self._renderer_model is not model:
            self.close()
            off_w = int(model.vis.global_.offwidth)
            off_h = int(model.vis.global_.offheight)
            width = min(self._cfg.width, off_w) if off_w > 0 else self._cfg.width
            height = min(self._cfg.height, off_h) if off_h > 0 else self._cfg.height
            self._renderer = mujoco.Renderer(model, height=height, width=width)
            self._renderer_model = model
        return self._renderer

    def render_overhead_rgb(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        camera_name: str | None = None,
    ) -> NDArray[np.uint8]:
        renderer = self._ensure_renderer(model)
        cam = camera_name or self._cfg.camera_name
        renderer.update_scene(data, camera=cam, scene_option=self._scene_opt)
        return np.asarray(renderer.render(), dtype=np.uint8)

    def _belt_roi_mask(self, cam: PinholeCamera) -> NDArray[np.uint8]:
        z_top = self._wcfg.conveyor_top_z + 2.0 * self._wcfg.workpiece_half_size[2]
        cx = self._wcfg.conveyor_x
        cy = self._wcfg.conveyor_aoi_y
        hx = self._cfg.roi_half_x_m
        hy = self._cfg.roi_half_y_m
        corners = [
            np.array([cx - hx, cy - hy, z_top], dtype=np.float64),
            np.array([cx + hx, cy - hy, z_top], dtype=np.float64),
            np.array([cx + hx, cy + hy, z_top], dtype=np.float64),
            np.array([cx - hx, cy + hy, z_top], dtype=np.float64),
        ]
        pts = np.rint(
            np.array([project_world_to_pixel(pt, cam) for pt in corners], dtype=np.float64)
        ).astype(np.int32)
        mask = np.zeros((cam.height, cam.width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        return mask

    def _segment_workpiece_masks(
        self, hsv: NDArray[np.uint8], roi_mask: NDArray[np.uint8]
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
        yellow = cv2.inRange(hsv, np.array([15, 55, 90]), np.array([42, 255, 255]))
        red_lo = cv2.inRange(hsv, np.array([0, 55, 80]), np.array([12, 255, 255]))
        red_hi = cv2.inRange(hsv, np.array([165, 55, 80]), np.array([180, 255, 255]))
        red = cv2.bitwise_or(red_lo, red_hi)
        blue_unlabeled = cv2.inRange(hsv, np.array([95, 55, 80]), np.array([135, 255, 255]))

        yellow = cv2.bitwise_and(yellow, roi_mask)
        red = cv2.bitwise_and(red, roi_mask)
        blue_unlabeled = cv2.bitwise_and(blue_unlabeled, roi_mask)
        combined = cv2.bitwise_or(cv2.bitwise_or(yellow, red), blue_unlabeled)
        kernel = np.ones((3, 3), dtype=np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        return (
            np.asarray(combined, dtype=np.uint8),
            np.asarray(yellow, dtype=np.uint8),
            np.asarray(red, dtype=np.uint8),
            np.asarray(blue_unlabeled, dtype=np.uint8),
        )

    def inspect_frame(
        self,
        rgb: NDArray[np.uint8],
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        expect_motion: bool = False,
    ) -> AoiDetection:
        """Inspect an overhead RGB frame.

        Pass ``expect_motion=True`` only when observable scene motion is expected (e.g., belt
        running with a workpiece in FOV or photoeye triggered) so untextured rollers on an empty
        belt do not false-trigger the camera-freeze watchdog.
        """
        if self._watchdog.observe(rgb, active=expect_motion):
            return AoiDetection(
                found=False,
                verdict=InspectionVerdict.PENDING,
                camera_frozen=True,
                reason="camera_freeze_detected",
            )

        height, width = rgb.shape[:2]
        cam = build_pinhole_camera(model, data, self._cfg.camera_name, width, height)
        roi_mask = self._belt_roi_mask(cam)
        hsv = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), dtype=np.uint8)
        combined, yellow, red, blue_unlabeled = self._segment_workpiece_masks(hsv, roi_mask)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= self._cfg.min_contour_area_px]
        if not valid:
            return AoiDetection(found=False, reason="no_workpiece")

        contour = max(valid, key=cv2.contourArea)
        rect = cv2.minAreaRect(contour)
        (u_c, v_c), _size, raw_angle = rect
        yaw_deg = _normalize_box_yaw_deg(float(raw_angle))
        x_b, y_b, w_b, h_b = cv2.boundingRect(contour)

        # Unproject lit top-face centroid onto workpiece top plane Z_top.
        z_top = self._wcfg.conveyor_top_z + 2.0 * self._wcfg.workpiece_half_size[2]
        wx, wy = unproject_pixel_to_plane_z(float(u_c), float(v_c), z_top, cam)

        obj_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(obj_mask, [contour], -1, 255, thickness=-1)
        total_px = max(1, int(cv2.countNonZero(obj_mask)))
        red_ratio = int(cv2.countNonZero(cv2.bitwise_and(red, obj_mask))) / total_px
        blue_ratio = int(cv2.countNonZero(cv2.bitwise_and(blue_unlabeled, obj_mask))) / total_px
        yellow_ratio = int(cv2.countNonZero(cv2.bitwise_and(yellow, obj_mask))) / total_px

        verdict, confidence, reason = self._classify_ratios(
            red_ratio=red_ratio,
            blue_ratio=blue_ratio,
            yellow_ratio=yellow_ratio,
            yaw_deg=yaw_deg,
        )
        return AoiDetection(
            found=True,
            world_xy=(wx, wy),
            yaw_deg=yaw_deg,
            verdict=verdict,
            confidence=confidence,
            bbox_px=(int(x_b), int(y_b), int(w_b), int(h_b)),
            camera_frozen=False,
            reason=reason,
        )

    def _classify_ratios(
        self,
        *,
        red_ratio: float,
        blue_ratio: float,
        yellow_ratio: float,
        yaw_deg: float,
    ) -> tuple[InspectionVerdict, float, str]:
        if red_ratio >= 0.25:
            return (
                InspectionVerdict.REJECT_SCRATCH,
                min(0.99, 0.70 + 0.30 * red_ratio),
                "surface_scratch_defect",
            )
        if blue_ratio >= 0.40:
            return (
                InspectionVerdict.REJECT_MISSING_LABEL,
                min(0.99, 0.70 + 0.30 * blue_ratio),
                "missing_yellow_label",
            )
        if yellow_ratio < self._cfg.min_pass_yellow_ratio:
            dominant = (
                InspectionVerdict.REJECT_SCRATCH
                if red_ratio >= blue_ratio
                else InspectionVerdict.REJECT_MISSING_LABEL
            )
            return (dominant, 0.85, "insufficient_nominal_label_coverage")
        if abs(yaw_deg) > self._cfg.misalign_deg_threshold:
            conf = min(0.99, 0.75 + 0.01 * abs(yaw_deg))
            return (
                InspectionVerdict.REJECT_MISALIGNED,
                conf,
                f"yaw_misaligned_{yaw_deg:+.1f}deg",
            )
        return (
            InspectionVerdict.PASS,
            min(0.99, 0.75 + 0.24 * yellow_ratio),
            "nominal_pass",
        )

    def inspect_live(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        expect_motion: bool = False,
    ) -> tuple[AoiDetection, NDArray[np.uint8]]:
        rgb = self.render_overhead_rgb(model, data)
        det = self.inspect_frame(rgb, model, data, expect_motion=expect_motion)
        return det, rgb

    def annotate_frame(self, rgb: NDArray[np.uint8], detection: AoiDetection) -> NDArray[np.uint8]:
        out = rgb.copy()
        if detection.camera_frozen:
            cv2.rectangle(out, (4, 4), (out.shape[1] - 5, out.shape[0] - 5), (220, 38, 38), 3)
            cv2.putText(
                out,
                "CAMERA FREEZE FAULT",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (220, 38, 38),
                2,
            )
            return out

        if not detection.found or detection.bbox_px is None:
            cv2.putText(
                out,
                "AOI: STANDBY",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 190, 200),
                1,
            )
            return out

        x, y, w, h = detection.bbox_px
        color = (62, 168, 120) if detection.verdict == InspectionVerdict.PASS else (220, 38, 38)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cx, cy = x + w // 2, y + h // 2
        cv2.drawMarker(out, (cx, cy), color, cv2.MARKER_CROSS, 10, 1)
        label = f"{detection.verdict.value} ({detection.yaw_deg:+.1f}deg)"
        cv2.putText(out, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
        if detection.world_xy is not None:
            pos_txt = (
                f"X={detection.world_xy[0] * 1000:.1f}mm Y={detection.world_xy[1] * 1000:.1f}mm"
            )
            cv2.putText(
                out, pos_txt, (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
            )
        return out
