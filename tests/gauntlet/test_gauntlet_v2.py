from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from open_workcell.cli.main import app
from open_workcell.core.models import PlantSensorFrame
from open_workcell.gauntlet import (
    EpisodeFrameRecord,
    SafetyLimits,
    check_frame_safety,
    compare_paired_runs,
    derive_episode_seed,
    fork_plant_from_mcap,
    load_episode_mcap,
    record_episode_mcap,
    run_gauntlet,
)
from open_workcell.robotics.spec import WorkcellConfig
from open_workcell.runtime import PhysicsPlant


def test_crn_seed_determinism_and_exact_mcnemar_verdicts() -> None:
    s1 = derive_episode_seed("suite-a", "T1", 0)
    s2 = derive_episode_seed("suite-a", "T1", 0)
    s3 = derive_episode_seed("suite-a", "T1", 1)
    assert s1 == s2
    assert s1 != s3

    better = compare_paired_runs([False] * 10, [True] * 10)
    assert better.verdict == "BETTER"
    assert better.p_value < 0.05

    worse = compare_paired_runs([True] * 10, [False] * 10)
    assert worse.verdict == "WORSE"
    assert worse.p_value < 0.05

    tied = compare_paired_runs([True, True, False], [True, True, False])
    assert tied.verdict == "INDISTINGUISHABLE"
    assert tied.p_value == 1.0

    # Discordant tie (n01 == n10 > 0) must be INDISTINGUISHABLE, never WORSE.
    balanced = compare_paired_runs([True, False], [False, True])
    assert balanced.verdict == "INDISTINGUISHABLE"
    assert balanced.p_value == 1.0

    with pytest.raises(ValueError, match="identical length"):
        compare_paired_runs([True], [True, False])
    with pytest.raises(ValueError, match="non-empty"):
        compare_paired_runs([], [])
    with pytest.raises(ValueError, match="alpha"):
        compare_paired_runs([True], [False], alpha=float("nan"))
    with pytest.raises(ValueError, match="alpha"):
        compare_paired_runs([True], [False], alpha=1.0)


def test_safety_veto_catches_nan_overtorque_and_overheat() -> None:
    limits = SafetyLimits(max_arm_torque_nm=250.0, max_motor_temp_c=85.0)
    ok, _ = check_frame_safety(PlantSensorFrame(sim_time_s=0.1), limits)
    assert ok is True

    ok_nan, reason_nan = check_frame_safety(
        PlantSensorFrame(sim_time_s=0.1, belt_speed_mps=float("nan")), limits
    )
    assert ok_nan is False
    assert "non_finite" in reason_nan

    ok_trq, reason_trq = check_frame_safety(
        PlantSensorFrame(sim_time_s=0.1, arm_torque_nm=(0.0, 260.0, 0.0, 0.0, 0.0, 0.0)), limits
    )
    assert ok_trq is False
    assert "arm_torque_exceeded" in reason_trq

    ok_tmp, reason_tmp = check_frame_safety(
        PlantSensorFrame(sim_time_s=0.1, motor_temp_c=91.0), limits
    )
    assert ok_tmp is False
    assert "motor_temp_exceeded" in reason_tmp


def test_full_v2_gauntlet_t0_to_t4_with_mcap_recording_and_deterministic_fork(
    tmp_path: Path,
) -> None:
    mcap_dir = tmp_path / "mcap"
    report = run_gauntlet(
        tiers=("T0", "T1", "T2", "T3", "T4"),
        episodes_per_tier=1,
        mcap_dir=mcap_dir,
    )
    assert report.passed is True, json.dumps(report.to_dict(), indent=2)
    assert len(report.tiers) == 5

    # Verify T3 .mcap recording persists qpos/qvel/ctrl and forks MuJoCo state deterministically.
    t3_mcap = mcap_dir / "T3_ep0.mcap"
    assert t3_mcap.exists()
    records = load_episode_mcap(t3_mcap)
    assert len(records) >= 3

    target_rec = records[len(records) // 2]
    assert len(target_rec.ctrl) > 0
    plant = PhysicsPlant(config=WorkcellConfig())
    restored = fork_plant_from_mcap(t3_mcap, target_rec.tick, plant)
    assert restored.tick == target_rec.tick
    with plant.locked_model_data() as (_model, data):
        assert np.allclose(data.qpos, np.asarray(target_rec.qpos))
        assert np.allclose(data.qvel, np.asarray(target_rec.qvel))
        assert np.allclose(data.ctrl, np.asarray(target_rec.ctrl))

    # Missing tick or non-finite timestamp raises ValueError cleanly.
    with pytest.raises(ValueError, match="not found"):
        fork_plant_from_mcap(t3_mcap, 999999, plant)

    bad_rec = EpisodeFrameRecord(
        tick=0,
        sim_time_s=float("nan"),
        state="IDLE",
        fault="NONE",
        belt_speed_mps=0.0,
        motor_current_a=0.0,
        qpos=[0.0],
        qvel=[0.0],
    )
    with pytest.raises(ValueError, match="sim_time_s"):
        record_episode_mcap(tmp_path / "bad.mcap", [bad_rec])


def test_gauntlet_cli_json_human_and_invalid_tiers() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["gauntlet", "--tiers", "T0,T4", "--episodes", "1", "--json"])
    assert res.exit_code == 0, res.stdout
    parsed = json.loads(res.stdout)
    assert parsed["passed"] is True
    assert [t["tier"] for t in parsed["tiers"]] == ["T0", "T4"]

    res_txt = runner.invoke(app, ["gauntlet", "--tiers", "T4", "--episodes", "1"])
    assert res_txt.exit_code == 0
    assert "[PASS] T4" in res_txt.stdout

    assert runner.invoke(app, ["gauntlet", "--tiers", ""]).exit_code == 2
    assert runner.invoke(app, ["gauntlet", "--tiers", "T9"]).exit_code == 2
