from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from open_workcell.core.models import FaultCode, InspectionVerdict, LineState, StationCommand
from open_workcell.plc.line_sim import ConveyorLineSimulator
from open_workcell.robotics import (
    WORKPIECE_BODY_NAME,
    WORKPIECE_JOINT_NAME,
    PickAndPlacePhase,
    WorkcellConfig,
    compile_workcell,
    is_position_in_bin,
    reset_workcell_to_home,
)
from open_workcell.vision import WorkcellVisionBridge


@dataclass(frozen=True)
class EpisodeReport:
    tier: str
    episode: int
    passed: bool
    verdict: str
    expected_bin: str
    loc_err_mm: float
    elapsed_s: float


def run_gauntlet() -> list[EpisodeReport]:
    cfg = WorkcellConfig()
    reports: list[EpisodeReport] = []

    scenarios = [
        ("T0_nominal", 0, 0.0, 0.0, 1.0, None, InspectionVerdict.PASS),
        ("T1_offset_xy", 1, 0.018, -0.015, 1.0, None, InspectionVerdict.PASS),
        ("T1_offset_xy", 2, -0.015, 0.018, 1.0, None, InspectionVerdict.PASS),
        (
            "T2_scratch_mass",
            3,
            0.010,
            0.010,
            1.35,
            InspectionVerdict.REJECT_SCRATCH,
            InspectionVerdict.REJECT_SCRATCH,
        ),
        (
            "T2_missing_label",
            4,
            -0.010,
            -0.010,
            0.75,
            InspectionVerdict.REJECT_MISSING_LABEL,
            InspectionVerdict.REJECT_MISSING_LABEL,
        ),
    ]

    for tier, ep_idx, dx, dy, mass_scale, defect, expected_verdict in scenarios:
        t0 = time.perf_counter()
        model, data = compile_workcell(cfg)
        model.body(WORKPIECE_BODY_NAME).mass[0] *= mass_scale
        reset_workcell_to_home(model, data, cfg)

        data.joint(WORKPIECE_JOINT_NAME).qpos[0] = cfg.conveyor_pick_xy[0] + dx
        data.joint(WORKPIECE_JOINT_NAME).qpos[1] = cfg.conveyor_pick_xy[1] + dy
        mujoco.mj_forward(model, data)
        for _ in range(80):
            mujoco.mj_step(model, data)

        true_xy = data.body(WORKPIECE_BODY_NAME).xpos[:2].copy()
        sim = ConveyorLineSimulator(initial_state=LineState.AUTO_RUN)
        bridge = WorkcellVisionBridge(model, sim, config=cfg)
        inspection, phase = bridge.inspect_and_sort(
            data,
            workpiece_id=f"gauntlet-{ep_idx}",
            injected_defect=defect,
            settle_steps=300,
        )

        loc_err_mm = float(
            np.hypot(
                inspection.workpiece.position_x - true_xy[0],
                inspection.workpiece.position_y - true_xy[1],
            )
            * 1000.0
        )
        expected_xy = (
            cfg.good_bin_xy
            if expected_verdict == InspectionVerdict.PASS
            else cfg.reject_bin_xy
        )
        in_bin = is_position_in_bin(data.body(WORKPIECE_BODY_NAME).xpos, expected_xy, cfg)
        passed = (
            phase == PickAndPlacePhase.DONE
            and inspection.workpiece.verdict == expected_verdict
            and in_bin
            and bool(np.all(np.isfinite(data.qpos)))
        )
        reports.append(
            EpisodeReport(
                tier=tier,
                episode=ep_idx,
                passed=passed,
                verdict=inspection.workpiece.verdict.value,
                expected_bin="good" if expected_verdict == InspectionVerdict.PASS else "reject",
                loc_err_mm=round(loc_err_mm, 2),
                elapsed_s=round(time.perf_counter() - t0, 3),
            )
        )

    # T3 safety & E-Stop recovery check
    t0 = time.perf_counter()
    sim = ConveyorLineSimulator(initial_state=LineState.AUTO_RUN)
    sim.inject_fault(FaultCode.E_STOP_ACTIVE)
    estop_ok = sim.state == LineState.E_STOP
    sim.apply_command(StationCommand.RESET)
    sim.apply_command(StationCommand.HOME)
    sim.apply_command(StationCommand.START)
    reports.append(
        EpisodeReport(
            tier="T3_estop_recovery",
            episode=5,
            passed=estop_ok and sim.state == LineState.AUTO_RUN,
            verdict="SAFETY_OK",
            expected_bin="n/a",
            loc_err_mm=0.0,
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
    )
    return reports


if __name__ == "__main__":
    results = run_gauntlet()
    print(json.dumps([asdict(r) for r in results], indent=2))
    if not all(r.passed for r in results):
        sys.exit(1)
