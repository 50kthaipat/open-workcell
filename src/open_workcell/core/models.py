from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class LineState(StrEnum):
    INIT = "INIT"
    HOMING = "HOMING"
    IDLE = "IDLE"
    AUTO_RUN = "AUTO_RUN"
    PAUSE = "PAUSE"
    FAULT = "FAULT"
    E_STOP = "E_STOP"


class StationCommand(StrEnum):
    INITIALIZE = "INITIALIZE"
    HOME = "HOME"
    START = "START"
    PAUSE = "PAUSE"
    RESUME = "RESUME"
    STOP = "STOP"
    RESET = "RESET"
    TRIGGER_FAULT = "TRIGGER_FAULT"
    E_STOP = "E_STOP"


class FaultCode(StrEnum):
    NONE = "NONE"
    CONVEYOR_JAM = "CONVEYOR_JAM"
    MOTOR_OVERHEAT = "MOTOR_OVERHEAT"
    VISION_TIMEOUT = "VISION_TIMEOUT"
    ROBOT_COLLISION = "ROBOT_COLLISION"
    E_STOP_ACTIVE = "E_STOP_ACTIVE"


class InspectionVerdict(StrEnum):
    PENDING = "PENDING"
    PASS = "PASS"
    REJECT_SCRATCH = "REJECT_SCRATCH"
    REJECT_MISALIGNED = "REJECT_MISALIGNED"
    REJECT_MISSING_LABEL = "REJECT_MISSING_LABEL"


class Workpiece(BaseModel):
    workpiece_id: str = Field(min_length=1)
    position_x: float
    position_y: float
    yaw_rad: float = 0.0
    verdict: InspectionVerdict = InspectionVerdict.PENDING
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    cycle_time_s: float | None = Field(default=None, ge=0.0)


class LineTelemetry(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    state: LineState
    fault: FaultCode = FaultCode.NONE
    conveyor_speed_mps: float = Field(ge=0.0)
    motor_temp_c: float = Field(ge=-20.0, le=200.0)
    motor_vibration_rms: float = Field(ge=0.0)
    motor_current_a: float = Field(ge=0.0)
    total_parts: int = Field(ge=0)
    good_parts: int = Field(ge=0)
    rejected_parts: int = Field(ge=0)
    diverter_active: bool = False

    @model_validator(mode="after")
    def _validate_part_counts(self) -> LineTelemetry:
        if self.good_parts + self.rejected_parts > self.total_parts:
            raise ValueError("good_parts + rejected_parts cannot exceed total_parts")
        return self


class OeeSnapshot(BaseModel):
    availability: float = Field(ge=0.0, le=1.0)
    performance: float = Field(ge=0.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    oee: float = Field(ge=0.0, le=1.0)
    scrap_cost_thb: float = Field(ge=0.0)
    downtime_cost_thb: float = Field(ge=0.0)
