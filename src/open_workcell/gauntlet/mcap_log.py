from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from mcap.reader import make_reader
from mcap.writer import Writer

from open_workcell.core.models import ActuatorCommandFrame
from open_workcell.runtime.plant import PhysicsPlant

_TOPIC_STATE = "/workcell/state"


@dataclass(frozen=True, slots=True)
class EpisodeFrameRecord:
    tick: int
    sim_time_s: float
    state: str
    fault: str
    belt_speed_mps: float
    motor_current_a: float
    qpos: list[float]
    qvel: list[float]
    ctrl: list[float] = field(default_factory=list)
    act: list[float] = field(default_factory=list)


def _validate_finite_list(values: list[float], name: str) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"Non-finite value detected in MCAP {name}")


def record_episode_mcap(path: str | Path, records: list[EpisodeFrameRecord]) -> Path:
    """Persist episode state and MuJoCo (qpos, qvel, ctrl, act) checkpoints to .mcap."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        writer = Writer(fh)
        writer.start(profile="open_workcell_v2", library="open-workcell")
        schema_id = writer.register_schema(
            name="open_workcell.EpisodeFrameRecord",
            encoding="jsonschema",
            data=b'{"type":"object"}',
        )
        channel_id = writer.register_channel(
            schema_id=schema_id,
            topic=_TOPIC_STATE,
            message_encoding="json",
        )
        for rec in records:
            if not math.isfinite(rec.sim_time_s) or rec.sim_time_s < 0.0:
                raise ValueError(f"Invalid non-finite or negative sim_time_s: {rec.sim_time_s}")
            _validate_finite_list(rec.qpos, "qpos")
            _validate_finite_list(rec.qvel, "qvel")
            _validate_finite_list(rec.ctrl, "ctrl")
            _validate_finite_list(rec.act, "act")

            ts_ns = max(0, round(rec.sim_time_s * 1_000_000_000))
            payload = json.dumps(
                {
                    "tick": rec.tick,
                    "sim_time_s": rec.sim_time_s,
                    "state": rec.state,
                    "fault": rec.fault,
                    "belt_speed_mps": rec.belt_speed_mps,
                    "motor_current_a": rec.motor_current_a,
                    "qpos": rec.qpos,
                    "qvel": rec.qvel,
                    "ctrl": rec.ctrl,
                    "act": rec.act,
                },
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            writer.add_message(
                channel_id=channel_id,
                log_time=ts_ns,
                publish_time=ts_ns,
                data=payload,
            )
        writer.finish()
    return out_path


def load_episode_mcap(path: str | Path) -> list[EpisodeFrameRecord]:
    """Load recorded episode checkpoints from an .mcap file."""
    records: list[EpisodeFrameRecord] = []
    with Path(path).open("rb") as fh:
        reader = make_reader(fh)
        for _schema, channel, message in reader.iter_messages(topics=[_TOPIC_STATE]):
            if channel.topic != _TOPIC_STATE:
                continue
            obj = json.loads(message.data.decode("utf-8"))
            records.append(
                EpisodeFrameRecord(
                    tick=int(obj["tick"]),
                    sim_time_s=float(obj["sim_time_s"]),
                    state=str(obj["state"]),
                    fault=str(obj["fault"]),
                    belt_speed_mps=float(obj["belt_speed_mps"]),
                    motor_current_a=float(obj["motor_current_a"]),
                    qpos=[float(v) for v in obj["qpos"]],
                    qvel=[float(v) for v in obj["qvel"]],
                    ctrl=[float(v) for v in obj.get("ctrl", [])],
                    act=[float(v) for v in obj.get("act", [])],
                )
            )
    return records


def fork_plant_from_mcap(
    path: str | Path,
    tick: int,
    plant: PhysicsPlant,
) -> EpisodeFrameRecord:
    """Restore a PhysicsPlant's MuJoCo state deterministically from an .mcap tick checkpoint."""
    records = load_episode_mcap(path)
    match = next((r for r in records if r.tick == tick), None)
    if match is None:
        raise ValueError(f"Tick {tick} not found in MCAP recording {path}")

    if not math.isfinite(match.sim_time_s):
        raise ValueError(f"Non-finite sim_time_s in MCAP tick {tick}")
    _validate_finite_list(match.qpos, "qpos")
    _validate_finite_list(match.qvel, "qvel")
    _validate_finite_list(match.ctrl, "ctrl")
    _validate_finite_list(match.act, "act")

    with plant.locked_model_data() as (model, data):
        if len(match.qpos) != model.nq or len(match.qvel) != model.nv:
            raise ValueError("MCAP checkpoint dimensions do not match PhysicsPlant model")
        if match.ctrl and len(match.ctrl) != model.nu:
            raise ValueError("MCAP checkpoint ctrl length does not match PhysicsPlant model")
        if match.act and len(match.act) != model.na:
            raise ValueError("MCAP checkpoint act length does not match PhysicsPlant model")

        data.qpos[:] = np.asarray(match.qpos, dtype=np.float64)
        data.qvel[:] = np.asarray(match.qvel, dtype=np.float64)
        if match.ctrl:
            data.ctrl[:] = np.asarray(match.ctrl, dtype=np.float64)
        if match.act and model.na > 0:
            data.act[:] = np.asarray(match.act, dtype=np.float64)
        data.time = match.sim_time_s
        mujoco.mj_forward(model, data)

    energized = match.state not in ("E_STOP", "FAULT")
    plant.observe_post_step(
        ActuatorCommandFrame(torque_enable=energized, engage_brakes=not energized)
    )
    return match
