from __future__ import annotations

from dataclasses import dataclass

from mujoco.studio import messages


@dataclass(frozen=True)
class SetConveyorSpeedEvent(messages.Event):
    speed_mps: float


@dataclass(frozen=True)
class InjectFaultEvent(messages.Event):
    jam_active: bool


@dataclass(frozen=True)
class TriggerEstopEvent(messages.Event):
    active: bool


@dataclass(frozen=True)
class WorkcellTelemetrySnapshot(messages.Snapshot):
    sim_time_s: float
    belt_speed_mps: float
    motor_current_a: float
    motor_temp_c: float
    motor_vibration_mms: float
    pe_infeed: bool
    pe_aoi: bool
    pe_reject: bool
    pe_pick: bool
    torque_enabled: bool
