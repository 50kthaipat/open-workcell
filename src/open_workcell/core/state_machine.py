from __future__ import annotations

from dataclasses import dataclass

from open_workcell.core.models import (
    FaultCode,
    LineState,
    SafetyInterlockStatus,
    StationCommand,
)


class InvalidTransitionError(ValueError):
    """Raised when a state command violates industrial safety transition guards."""


@dataclass(frozen=True, slots=True)
class StateTransitionResult:
    previous_state: LineState
    current_state: LineState
    fault: FaultCode
    homed: bool


_BASE_TRANSITIONS: dict[tuple[LineState, StationCommand], LineState] = {
    (LineState.INIT, StationCommand.INITIALIZE): LineState.HOMING,
    (LineState.INIT, StationCommand.HOME): LineState.HOMING,
    (LineState.HOMING, StationCommand.HOME_COMPLETE): LineState.IDLE,
    (LineState.HOMING, StationCommand.STOP): LineState.IDLE,
    (LineState.IDLE, StationCommand.HOME): LineState.HOMING,
    (LineState.IDLE, StationCommand.START): LineState.AUTO_RUN,
    (LineState.IDLE, StationCommand.ENTER_MANUAL_JOG): LineState.MANUAL_JOG,
    (LineState.AUTO_RUN, StationCommand.PAUSE): LineState.PAUSE,
    (LineState.AUTO_RUN, StationCommand.STOP): LineState.IDLE,
    (LineState.MANUAL_JOG, StationCommand.EXIT_MANUAL_JOG): LineState.IDLE,
    (LineState.MANUAL_JOG, StationCommand.STOP): LineState.IDLE,
    (LineState.PAUSE, StationCommand.RESUME): LineState.AUTO_RUN,
    (LineState.PAUSE, StationCommand.STOP): LineState.IDLE,
    (LineState.FAULT, StationCommand.RESET): LineState.HOMING,
    (LineState.E_STOP, StationCommand.RESET): LineState.HOMING,
}

_REQUIRES_CHAIN_OK = frozenset(
    {
        StationCommand.INITIALIZE,
        StationCommand.HOME,
        StationCommand.HOME_COMPLETE,
        StationCommand.START,
        StationCommand.ENTER_MANUAL_JOG,
        StationCommand.RESUME,
        StationCommand.RESET,
    }
)

_REQUIRES_HOMED = frozenset(
    {
        StationCommand.START,
        StationCommand.ENTER_MANUAL_JOG,
        StationCommand.RESUME,
    }
)


def _initial_fault_for(state: LineState, explicit_fault: FaultCode | None) -> FaultCode:
    if state == LineState.E_STOP:
        return FaultCode.E_STOP_ACTIVE
    if state == LineState.FAULT:
        if explicit_fault is None or explicit_fault in (FaultCode.NONE, FaultCode.E_STOP_ACTIVE):
            return FaultCode.SAFETY_INTERLOCK
        return explicit_fault
    return FaultCode.NONE


class WorkcellStateMachine:
    """8-state industrial safety state machine with hardware interlock guards."""

    def __init__(
        self,
        initial_state: LineState = LineState.INIT,
        *,
        homed: bool | None = None,
        initial_fault: FaultCode | None = None,
    ) -> None:
        self._state = initial_state
        self._fault = _initial_fault_for(initial_state, initial_fault)
        if homed is None:
            self._homed = initial_state in (
                LineState.IDLE,
                LineState.AUTO_RUN,
                LineState.MANUAL_JOG,
                LineState.PAUSE,
            )
        else:
            self._homed = homed

    @property
    def state(self) -> LineState:
        return self._state

    @property
    def fault(self) -> FaultCode:
        return self._fault

    @property
    def homed(self) -> bool:
        return self._homed

    def _apply_estop(self, prev: LineState) -> StateTransitionResult:
        self._state = LineState.E_STOP
        self._fault = FaultCode.E_STOP_ACTIVE
        self._homed = False
        return StateTransitionResult(prev, self._state, self._fault, self._homed)

    def _apply_fault(self, prev: LineState, fault: FaultCode) -> StateTransitionResult:
        if self._state == LineState.E_STOP:
            raise InvalidTransitionError("Cannot downgrade E_STOP to FAULT before RESET")
        if fault in (FaultCode.NONE, FaultCode.E_STOP_ACTIVE):
            raise InvalidTransitionError(
                "TRIGGER_FAULT requires a non-NONE, non-E_STOP_ACTIVE FaultCode"
            )
        self._state = LineState.FAULT
        self._fault = fault
        self._homed = False
        return StateTransitionResult(prev, self._state, self._fault, self._homed)

    def _check_guards(
        self,
        command: StationCommand,
        interlock: SafetyInterlockStatus,
        physical_fault_cleared: bool,
    ) -> None:
        if command in _REQUIRES_CHAIN_OK and not interlock.chain_ok:
            raise InvalidTransitionError(
                f"Command {command.value} blocked: safety interlock chain is open"
            )
        if command in _REQUIRES_HOMED and not self._homed:
            raise InvalidTransitionError(
                f"Command {command.value} requires completed HOMING sequence"
            )
        if command == StationCommand.RESET and not physical_fault_cleared:
            raise InvalidTransitionError("Cannot RESET while physical fault is still active")

    def apply(
        self,
        command: StationCommand,
        *,
        fault: FaultCode = FaultCode.NONE,
        safety: SafetyInterlockStatus | None = None,
        physical_fault_cleared: bool = True,
    ) -> StateTransitionResult:
        prev = self._state
        if command == StationCommand.E_STOP:
            return self._apply_estop(prev)
        if command == StationCommand.TRIGGER_FAULT:
            return self._apply_fault(prev, fault)

        next_state = _BASE_TRANSITIONS.get((self._state, command))
        if next_state is None:
            raise InvalidTransitionError(
                f"Command {command.value} is not allowed in state {self._state.value}"
            )

        self._check_guards(command, safety or SafetyInterlockStatus(), physical_fault_cleared)

        if command == StationCommand.RESET:
            self._fault = FaultCode.NONE
            self._homed = False
        elif command == StationCommand.HOME_COMPLETE:
            self._homed = True
        elif next_state == LineState.HOMING:
            self._homed = False

        self._state = next_state
        return StateTransitionResult(prev, self._state, self._fault, self._homed)
