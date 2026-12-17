from __future__ import annotations

from dataclasses import dataclass

from open_workcell.core.models import FaultCode, LineState, StationCommand


class InvalidTransitionError(ValueError):
    """Raised when a command is illegal from the current safety state."""


@dataclass(frozen=True)
class StateTransitionResult:
    previous_state: LineState
    current_state: LineState
    fault: FaultCode


_TRANSITIONS: dict[tuple[LineState, StationCommand], LineState] = {
    (LineState.INIT, StationCommand.INITIALIZE): LineState.IDLE,
    (LineState.INIT, StationCommand.HOME): LineState.HOMING,
    (LineState.IDLE, StationCommand.HOME): LineState.HOMING,
    (LineState.IDLE, StationCommand.START): LineState.AUTO_RUN,
    (LineState.HOMING, StationCommand.HOME): LineState.IDLE,
    (LineState.HOMING, StationCommand.STOP): LineState.IDLE,
    (LineState.AUTO_RUN, StationCommand.PAUSE): LineState.PAUSE,
    (LineState.AUTO_RUN, StationCommand.STOP): LineState.IDLE,
    (LineState.PAUSE, StationCommand.RESUME): LineState.AUTO_RUN,
    (LineState.PAUSE, StationCommand.STOP): LineState.IDLE,
    (LineState.FAULT, StationCommand.RESET): LineState.HOMING,
    (LineState.E_STOP, StationCommand.RESET): LineState.HOMING,
}


class WorkcellStateMachine:
    """Enforces industrial safety transitions before any actuator command."""

    def __init__(self, initial_state: LineState = LineState.INIT) -> None:
        self._state = initial_state
        self._fault = (
            FaultCode.E_STOP_ACTIVE if initial_state == LineState.E_STOP else FaultCode.NONE
        )

    @property
    def state(self) -> LineState:
        return self._state

    @property
    def fault(self) -> FaultCode:
        return self._fault

    def apply(
        self,
        command: StationCommand,
        fault: FaultCode = FaultCode.NONE,
    ) -> StateTransitionResult:
        prev = self._state

        if command == StationCommand.E_STOP:
            self._state = LineState.E_STOP
            self._fault = FaultCode.E_STOP_ACTIVE
            return StateTransitionResult(prev, self._state, self._fault)

        if command == StationCommand.TRIGGER_FAULT:
            # E_STOP cannot be downgraded to FAULT until explicitly cleared via RESET.
            if self._state == LineState.E_STOP:
                raise InvalidTransitionError("Cannot enter FAULT while E_STOP is active")
            if fault == FaultCode.NONE:
                raise InvalidTransitionError("TRIGGER_FAULT requires a non-NONE FaultCode")
            self._state = LineState.FAULT
            self._fault = fault
            return StateTransitionResult(prev, self._state, self._fault)

        next_state = _TRANSITIONS.get((self._state, command))
        if next_state is None:
            raise InvalidTransitionError(
                f"Command {command.value} is not allowed in state {self._state.value}"
            )

        if command == StationCommand.RESET:
            self._fault = FaultCode.NONE

        self._state = next_state
        return StateTransitionResult(prev, self._state, self._fault)
