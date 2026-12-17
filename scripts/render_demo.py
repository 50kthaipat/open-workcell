from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import mujoco
import numpy as np

from open_workcell.core.models import InspectionVerdict, LineState
from open_workcell.plc.line_sim import ConveyorLineSimulator
from open_workcell.robotics import (
    PickAndPlaceController,
    PickAndPlacePhase,
    WorkcellConfig,
    compile_workcell,
    reset_workcell_to_home,
)
from open_workcell.vision import (
    AoiInspector,
    CameraCalibration,
    capture_overhead_frame,
    inject_synthetic_defect,
)


def _annotate_frame(
    rgb: np.ndarray,
    inset_rgb: np.ndarray,
    label: str,
    verdict: InspectionVerdict,
    phase: PickAndPlacePhase,
    line_state: LineState,
) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inset_bgr = cv2.cvtColor(inset_rgb, cv2.COLOR_RGB2BGR)
    bgr[12:144, 452:628] = inset_bgr
    cv2.rectangle(bgr, (452, 12), (628, 144), (56, 189, 248), 2)

    badge_color = (34, 197, 94) if verdict == InspectionVerdict.PASS else (68, 68, 239)
    cv2.rectangle(bgr, (0, 0), (430, 74), (15, 23, 42), -1)
    cv2.putText(
        bgr,
        f"{label} | {verdict.value}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        badge_color,
        2,
    )
    cv2.putText(
        bgr,
        f"PHASE: {phase.value} | STATE: {line_state.value}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (226, 232, 240),
        1,
    )
    return bgr


def _render_cycle_frames(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: WorkcellConfig,
    sim: ConveyorLineSimulator,
    ctrl: PickAndPlaceController,
    cal: CameraCalibration,
    inspector: AoiInspector,
    renderer: mujoco.Renderer,
    cam: mujoco.MjvCamera,
    tmp_dir: Path,
    start_idx: int,
    label: str,
    defect: InspectionVerdict | None,
) -> int:
    reset_workcell_to_home(model, data, cfg)
    for _ in range(40):
        mujoco.mj_step(model, data)

    overhead = capture_overhead_frame(model, data, width=cal.width, height=cal.height)
    if defect is not None:
        overhead = inject_synthetic_defect(overhead, defect)

    inspection = inspector.inspect(overhead, workpiece_id="wp-demo")
    verdict = inspection.workpiece.verdict
    sim.record_inspection(verdict)
    inset = cv2.resize(inspection.annotated_rgb, (176, 132))

    ctrl.start(data, verdict)
    frame_idx = start_idx
    for step in range(3000):
        phase = ctrl.run_step(data)
        if step % 28 == 0 or phase == PickAndPlacePhase.DONE:
            renderer.update_scene(data, camera=cam)
            bgr = _annotate_frame(
                renderer.render().copy(),
                inset,
                label,
                verdict,
                phase,
                sim.state,
            )
            cv2.imwrite(str(tmp_dir / f"frame_{frame_idx:04d}.png"), bgr)
            frame_idx += 1

        if phase == PickAndPlacePhase.DONE:
            for _ in range(120):
                ctrl.run_step(data)
            break
    return frame_idx


def render_demo(out_gif: Path = Path("docs/demo.gif")) -> None:
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    cfg = WorkcellConfig()
    model, data = compile_workcell(cfg)
    sim = ConveyorLineSimulator(initial_state=LineState.AUTO_RUN)
    ctrl = PickAndPlaceController(model, cfg)
    cal = CameraCalibration.from_mujoco(model, config=cfg)
    inspector = AoiInspector(cal, expected_xy=cfg.conveyor_pick_xy)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [0.20, 0.0, 0.34]
    cam.distance = 1.45
    cam.elevation = -28.0
    cam.azimuth = 135.0

    tmp_dir = Path(tempfile.mkdtemp(prefix="workcell_demo_"))
    frame_idx = 0
    try:
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            cycles = (
                ("CYCLE 1: NOMINAL PART", None),
                ("CYCLE 2: SCRATCH DEFECT", InspectionVerdict.REJECT_SCRATCH),
            )
            for label, defect in cycles:
                frame_idx = _render_cycle_frames(
                    model,
                    data,
                    cfg,
                    sim,
                    ctrl,
                    cal,
                    inspector,
                    renderer,
                    cam,
                    tmp_dir,
                    frame_idx,
                    label,
                    defect,
                )

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            "18",
            "-i",
            str(tmp_dir / "frame_%04d.png"),
            "-vf",
            "split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse",
            str(out_gif),
        ]
        subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    render_demo()
    print("Rendered docs/demo.gif")
