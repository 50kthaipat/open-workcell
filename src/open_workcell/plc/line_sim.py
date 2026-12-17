from __future__ import annotations

import threading
from datetime import UTC, datetime

from open_workcell.core.models import (
    FaultCode,
    InspectionVerdict,
    LineState,
    LineTelemetry,
    StationCommand,
)
from open_workcell.core.state_machine import StateTransitionResult, WorkcellStateMachine


class ConveyorLineSimulator:
    """Thread-safe conveyor line & motor drive simulator backed by WorkcellStateMachine."""

    def __init__(
        self,
        initial_state: LineState = LineState.INIT,
        nominal_speed_mps: float = 0.45,
        ambient_temp_c: float = 26.0,
    ) -> None:
        self._lock = threading.Lock()
        self._sm = WorkcellStateMachine(initial_state=initial_state)
        self._nominal_speed_mps = nominal_speed_mps
        self._ambient_temp_c = ambient_temp_c

        self._speed_mps = nominal_speed_mps if initial_state == LineState.AUTO_RUN else 0.0
        self._motor_temp_c = 42.0 if initial_state == LineState.AUTO_RUN else ambient_temp_c
        self._motor_vibration_rms = 0.72 if initial_state == LineState.AUTO_RUN else 0.05
        self._motor_current_a = 2.15 if initial_state == LineState.AUTO_RUN else 0.15
        self._total_parts = 0
        self._good_parts = 0
        self._rejected_parts = 0
        self._diverter_active = False

    @property
    def state(self) -> LineState:
        with self._lock:
            return self._sm.state

    @property
    def fault(self) -> FaultCode:
        with self._lock:
            return self._sm.fault

    def apply_command(
        self,
        command: StationCommand,
        fault: FaultCode = FaultCode.NONE,
    ) -> StateTransitionResult:
        with self._lock:
            result = self._sm.apply(command, fault=fault)
            if result.current_state != LineState.AUTO_RUN:
                self._speed_mps = 0.0
            if result.current_state in (LineState.E_STOP, LineState.FAULT):
                self._diverter_active = False
            return result

    def inject_fault(self, fault: FaultCode) -> StateTransitionResult:
        if fault == FaultCode.E_STOP_ACTIVE:
            return self.apply_command(StationCommand.E_STOP)
        return self.apply_command(StationCommand.TRIGGER_FAULT, fault=fault)

    def step(self, dt_s: float = 0.1) -> LineTelemetry:
        if dt_s < 0.0:
            raise ValueError("dt_s must be non-negative")
        with self._lock:
            alpha = min(1.0, dt_s * 2.0)
            state = self._sm.state
            fault = self._sm.fault

            if state == LineState.AUTO_RUN:
                target_speed = self._nominal_speed_mps
                target_temp = 44.0
                target_vib = 0.75
                target_curr = 2.20
            elif state == LineState.FAULT and fault == FaultCode.MOTOR_OVERHEAT:
                target_speed = 0.0
                target_temp = 94.0
                target_vib = 5.40
                target_curr = 5.80
            elif state == LineState.FAULT and fault == FaultCode.CONVEYOR_JAM:
                target_speed = 0.0
                target_temp = 58.0
                target_vib = 4.20
                target_curr = 6.90
            else:
                target_speed = 0.0
                target_temp = self._ambient_temp_c
                target_vib = 0.05
                target_curr = 0.15

            self._speed_mps += alpha * (target_speed - self._speed_mps)
            self._motor_temp_c += alpha * (target_temp - self._motor_temp_c)
            self._motor_vibration_rms += alpha * (target_vib - self._motor_vibration_rms)
            self._motor_current_a += alpha * (target_curr - self._motor_current_a)

            return self._build_telemetry_locked()

    def record_inspection(self, verdict: InspectionVerdict) -> LineTelemetry:
        if verdict == InspectionVerdict.PENDING:
            raise ValueError("Cannot record PENDING inspection verdict")
        with self._lock:
            self._total_parts += 1
            if verdict == InspectionVerdict.PASS:
                self._good_parts += 1
                self._diverter_active = False
            else:
                self._rejected_parts += 1
                self._diverter_active = True
            return self._build_telemetry_locked()

    def set_diverter(self, active: bool) -> LineTelemetry:
        with self._lock:
            self._diverter_active = bool(active)
            return self._build_telemetry_locked()

    def snapshot(self) -> LineTelemetry:
        with self._lock:
            return self._build_telemetry_locked()

    def _build_telemetry_locked(self) -> LineTelemetry:
        return LineTelemetry(
            timestamp=datetime.now(UTC),
            state=self._sm.state,
            fault=self._sm.fault,
            conveyor_speed_mps=max(0.0, self._speed_mps),
            motor_temp_c=self._motor_temp_c,
            motor_vibration_rms=max(0.0, self._motor_vibration_rms),
            motor_current_a=max(0.0, self._motor_current_a),
            total_parts=self._total_parts,
            good_parts=self._good_parts,
            rejected_parts=self._rejected_parts,
            diverter_active=self._diverter_active,
        )
