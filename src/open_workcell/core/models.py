from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class LineState(StrEnum):
    INIT = "INIT"
    HOMING = "HOMING"
    IDLE = "IDLE"
    AUTO_RUN = "AUTO_RUN"
    MANUAL_JOG = "MANUAL_JOG"
    PAUSE = "PAUSE"
    FAULT = "FAULT"
    E_STOP = "E_STOP"


class StationCommand(StrEnum):
    INITIALIZE = "INITIALIZE"
    HOME = "HOME"
    HOME_COMPLETE = "HOME_COMPLETE"
    START = "START"
    ENTER_MANUAL_JOG = "ENTER_MANUAL_JOG"
    EXIT_MANUAL_JOG = "EXIT_MANUAL_JOG"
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
    SAFETY_INTERLOCK = "SAFETY_INTERLOCK"
    E_STOP_ACTIVE = "E_STOP_ACTIVE"


class InspectionVerdict(StrEnum):
    PENDING = "PENDING"
    PASS = "PASS"
    REJECT_SCRATCH = "REJECT_SCRATCH"
    REJECT_MISALIGNED = "REJECT_MISALIGNED"
    REJECT_MISSING_LABEL = "REJECT_MISSING_LABEL"


@dataclass(frozen=True, slots=True)
class SafetyInterlockStatus:
    estop_button_pressed: bool = False
    guard_closed: bool = True
    light_curtain_clear: bool = True

    @property
    def chain_ok(self) -> bool:
        return (not self.estop_button_pressed) and self.guard_closed and self.light_curtain_clear


@dataclass(frozen=True, slots=True)
class PlantSensorFrame:
    """Immutable PLC Input Image (I) sampled from live MuJoCo sensordata."""

    sim_time_s: float
    belt_speed_mps: float = 0.0
    motor_torque_nm: float = 0.0
    motor_current_a: float = 0.0
    motor_temp_c: float = 26.0
    motor_vibration_mms: float = 0.0
    pusher_pos_m: float = 0.0
    pe_infeed: bool = False
    pe_aoi: bool = False
    pe_reject: bool = False
    pe_pick: bool = False
    touch_finger_n: tuple[float, float] = (0.0, 0.0)
    touch_good_bin_n: float = 0.0
    touch_reject_bin_n: float = 0.0
    touch_pusher_n: float = 0.0
    arm_qpos_rad: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    arm_qvel_rads: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    arm_torque_nm: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gripper_qpos_m: tuple[float, float] = (0.035, 0.035)
    tcp_pose_m: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    unexpected_arm_contact: bool = False


@dataclass(frozen=True, slots=True)
class ActuatorCommandFrame:
    """Immutable PLC Output Image (Q) applied to MuJoCo actuators by SafetyGate."""

    torque_enable: bool = False
    engage_brakes: bool = True
    conveyor_omega_rads: float = 0.0
    pusher_target_m: float = 0.0
    arm_target_rad: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gripper_target_m: tuple[float, float] = (0.035, 0.035)


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Typed command intent queued from Modbus TCP, OPC-UA, MQTT, CLI, or SCADA HMI."""

    command: StationCommand
    source: str = "internal"
    fault: FaultCode = FaultCode.NONE
    belt_speed_sp_mps: float | None = None
    pusher_override: bool | None = None
    jog_arm_rad: tuple[float, ...] | None = None
    jog_gripper_m: float | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


class Workpiece(BaseModel):
    workpiece_id: str = Field(min_length=1)
    position_x: float
    position_y: float
    yaw_rad: float = 0.0
    verdict: InspectionVerdict = InspectionVerdict.PENDING
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    cycle_time_s: float | None = Field(default=None, ge=0.0)


class OeeSnapshot(BaseModel):
    availability: float = Field(ge=0.0, le=1.0)
    performance: float = Field(ge=0.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    oee: float = Field(ge=0.0, le=1.0)
    total_parts: int = Field(default=0, ge=0)
    good_parts: int = Field(default=0, ge=0)
    rejected_parts: int = Field(default=0, ge=0)
    scrap_cost_thb: float = Field(ge=0.0)
    downtime_cost_thb: float = Field(ge=0.0)


@dataclass(frozen=True, slots=True)
class WorkcellSnapshot:
    """Atomic read-only snapshot published from PlcRuntime to OT servers and SCADA UI."""

    seq: int
    timestamp: datetime
    state: LineState
    fault: FaultCode
    safety: SafetyInterlockStatus
    sensors: PlantSensorFrame
    actuators: ActuatorCommandFrame
    total_parts: int = 0
    good_parts: int = 0
    rejected_parts: int = 0
    oee: float = 0.0
    anomaly_score: float = 0.0
    is_anomaly: bool = False
