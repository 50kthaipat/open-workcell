from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mcap.reader import make_reader
from mcap.writer import Writer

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


def record_episode_mcap(path: str | Path, records: list[EpisodeFrameRecord]) -> Path:
    """Persist episode state and MuJoCo (qpos, qvel) checkpoints to a standard .mcap log."""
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
                },
                separators=(",", ":"),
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

    with plant.locked_model_data() as (model, data):
        if len(match.qpos) != model.nq or len(match.qvel) != model.nv:
            raise ValueError("MCAP checkpoint dimensions do not match PhysicsPlant model")
        data.qpos[:] = np.asarray(match.qpos, dtype=np.float64)
        data.qvel[:] = np.asarray(match.qvel, dtype=np.float64)
        data.time = match.sim_time_s
        mujoco.mj_forward(model, data)
    return match
