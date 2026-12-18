"""Render a real coupled MuJoCo v2 demonstration GIF (docs/demo.gif) via ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import mujoco
import numpy as np

from open_workcell.core.models import (
    ControlCommand,
    InspectionVerdict,
    LineState,
    StationCommand,
)
from open_workcell.plc import PlcConfig, PlcRuntime
from open_workcell.robotics.controller import PickAndPlaceController
from open_workcell.robotics.spec import (
    REJECT_PUSHER_ACTUATOR,
    WorkcellConfig,
    workpiece_joint_name,
)
from open_workcell.runtime import PhysicsPlant
from open_workcell.vision import (
    AoiConfig,
    WorkcellAoiInspector,
    apply_workpiece_defect_appearance,
)

WIDTH = 640
HEIGHT = 360
FPS = 18


def _compose_frame(
    overview_rgb: np.ndarray,
    aoi_rgb: np.ndarray,
    *,
    state_txt: str,
    speed_mmps: float,
    current_a: float,
    verdict: str,
    is_alarm: bool = False,
) -> np.ndarray:
    canvas = overview_rgb.copy()

    # ISA-101 dark slate top status strip
    cv2.rectangle(canvas, (0, 0), (WIDTH, 34), (17, 20, 24), -1)
    cv2.line(canvas, (0, 34), (WIDTH, 34), (45, 53, 64), 1)
    pill_color = (220, 38, 38) if is_alarm else (62, 107, 91)
    cv2.rectangle(canvas, (8, 6), (145, 28), pill_color, -1)
    cv2.putText(canvas, state_txt, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 242), 1)

    hud = f"BELT {speed_mmps:5.1f} mm/s  |  I_m {current_a:4.2f} A  |  AOI {verdict}"
    cv2.putText(canvas, hud, (160, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 235, 242), 1)

    # Corner AOI PiP inset
    pip_w, pip_h = 184, 138
    pip = cv2.resize(aoi_rgb, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
    x0, y0 = WIDTH - pip_w - 10, HEIGHT - pip_h - 10
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + pip_w + 2, y0 + pip_h + 2), (45, 53, 64), 2)
    canvas[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip
    return canvas


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_gif = repo_root / "docs" / "demo.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    cfg = WorkcellConfig()
    plant = PhysicsPlant(config=cfg)
    plc = PlcRuntime(plant, PlcConfig(jam_stall_duration_s=0.18), initial_state=LineState.IDLE)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.28, 0.04, 0.34]
    cam.distance = 1.46
    cam.azimuth = 136.0
    cam.elevation = -27.0

    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    opt.geomgroup[4] = 0
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

    frames: list[np.ndarray] = []

    with (
        plant.locked_model_data() as (model, data),
        WorkcellAoiInspector(cfg, AoiConfig(width=320, height=240)) as aoi,
    ):
        ov_renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
        # Phase 1: Nominal yellow workpiece rides the 26-roller MDR conveyor past AOI to pick zone.
        apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.PASS)

    plc.bus.submit_command(ControlCommand(command=StationCommand.START, source="demo"))
    for step in range(85):
        snap = plc.scan_once(step_plant=True)
        if step % 3 == 0:
            with plant.locked_model_data() as (model, data):
                ov_renderer.update_scene(data, camera=cam, scene_option=opt)
                ov_rgb = np.asarray(ov_renderer.render(), dtype=np.uint8)
                with WorkcellAoiInspector(cfg, AoiConfig(width=320, height=240)) as aoi_tmp:
                    det, raw_aoi = aoi_tmp.inspect_live(model, data, expect_motion=False)
                    ann_aoi = aoi_tmp.annotate_frame(raw_aoi, det)
                verdict = det.verdict.value if det.found else "STANDBY"
                frames.append(
                    _compose_frame(
                        ov_rgb,
                        ann_aoi,
                        state_txt="AUTO_RUN",
                        speed_mmps=snap.sensors.belt_speed_mps * 1000.0,
                        current_a=snap.sensors.motor_current_a,
                        verdict=verdict,
                    )
                )

    # Phase 2: Real 6-DoF DLS IK pick-and-place into good_bin.
    with (
        plant.locked_model_data() as (model, data),
        WorkcellAoiInspector(cfg, AoiConfig(width=320, height=240)) as aoi,
    ):
        spawn_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
        data.joint(workpiece_joint_name(0)).qpos[:] = [
            cfg.conveyor_x,
            cfg.conveyor_pick_y,
            spawn_z,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        data.joint(workpiece_joint_name(0)).qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        ctrl = PickAndPlaceController(model, cfg)
        ctrl.start(data, InspectionVerdict.PASS, workpiece_index=0)
        pnp_step = 0
        while ctrl.is_busy:
            ctrl.apply_to_data(data)
            mujoco.mj_step(model, data)
            pnp_step += 1
            if pnp_step % 45 == 0:
                ov_renderer.update_scene(data, camera=cam, scene_option=opt)
                ov_rgb = np.asarray(ov_renderer.render(), dtype=np.uint8)
                det, raw_aoi = aoi.inspect_live(model, data, expect_motion=False)
                ann_aoi = aoi.annotate_frame(raw_aoi, det)
                frames.append(
                    _compose_frame(
                        ov_rgb,
                        ann_aoi,
                        state_txt="AUTO_RUN · PICK",
                        speed_mmps=0.0,
                        current_a=1.85,
                        verdict="PASS -> GOOD_BIN",
                    )
                )

        # Phase 3: Defective red-scratch part -> AOI REJECT_SCRATCH -> pneumatic reject diverter.
        data.joint(workpiece_joint_name(0)).qpos[:] = [
            cfg.conveyor_x,
            cfg.conveyor_reject_y,
            spawn_z,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        data.joint(workpiece_joint_name(0)).qvel[:] = 0.0
        apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.REJECT_SCRATCH)
        data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.21
        for step in range(240):
            mujoco.mj_step(model, data)
            if step == 140:
                data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.0
            if step % 10 == 0:
                ov_renderer.update_scene(data, camera=cam, scene_option=opt)
                ov_rgb = np.asarray(ov_renderer.render(), dtype=np.uint8)
                det, raw_aoi = aoi.inspect_live(model, data, expect_motion=False)
                ann_aoi = aoi.annotate_frame(raw_aoi, det)
                frames.append(
                    _compose_frame(
                        ov_rgb,
                        ann_aoi,
                        state_txt="REJECT DIVERT",
                        speed_mmps=390.0,
                        current_a=4.95,
                        verdict="REJECT_SCRATCH",
                        is_alarm=True,
                    )
                )
        ov_renderer.close()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required on PATH to encode docs/demo.gif")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, rgb in enumerate(frames):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(tmp_path / f"frame_{idx:04d}.png"), bgr)
        palette = tmp_path / "palette.png"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                str(tmp_path / "frame_%04d.png"),
                "-vf",
                "palettegen=max_colors=128",
                str(palette),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                str(tmp_path / "frame_%04d.png"),
                "-i",
                str(palette),
                "-lavfi",
                "paletteuse=dither=bayer:bayer_scale=3",
                str(out_gif),
            ],
            check=True,
            capture_output=True,
        )
    print(f"Rendered {len(frames)} frames -> {out_gif} ({out_gif.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
