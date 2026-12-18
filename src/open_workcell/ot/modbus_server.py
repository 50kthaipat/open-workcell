from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import queue
import socket

from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

from open_workcell.core.models import (
    ControlCommand,
    FaultCode,
    LineState,
    StationCommand,
    WorkcellSnapshot,
)
from open_workcell.plc.runtime import PlcRuntime, clamp_i16, clamp_u16, rad_to_mrad_i16

_LOGGER = logging.getLogger(__name__)

# Discrete Inputs (FC 02, RO — Physical Plant Sensors)
DI_PE_INFEED = 0
DI_PE_AOI = 1
DI_PE_REJECT = 2
DI_PE_PICK = 3
DI_GRIPPER_CONTACT = 4
DI_PUSHER_EXTENDED = 5
DI_GUARD_CLOSED = 6
DI_LIGHT_CURTAIN_OK = 7
DI_TORQUE_ENABLED = 8

# Coils (FC 01/05/15, RW — PLC Outputs & Safety Commands)
COIL_CONVEYOR_ENABLE = 0
COIL_PUSHER_CMD = 1
COIL_GRIPPER_CLOSE = 2
COIL_ESTOP_CMD = 3
COIL_FAULT_RESET_PULSE = 4

# Input Registers (FC 04, RO — Live Physics Telemetry)
IR_STATE_CODE = 0
IR_FAULT_CODE = 1
IR_BELT_SPEED_MMPS = 2
IR_MOTOR_TORQUE_CNM = 3
IR_MOTOR_CURRENT_MA = 4
IR_MOTOR_TEMP_DXC = 5
IR_MOTOR_VIB_X100 = 6
IR_PUSHER_POS_MM = 7
IR_TOTAL_PARTS = 8
IR_GOOD_PARTS = 9
IR_REJECT_PARTS = 10
IR_ARM_JPOS_START = 11
IR_ARM_TRQ_START = 17
IR_OEE_BP = 23
IR_ANOMALY_SCORE_X1000 = 24

# Holding Registers (FC 03/06/16, RW — Commands & Setpoints)
HR_STATION_CMD = 0
HR_BELT_SPEED_SP_MMPS = 1
HR_JOG_JPOS_START = 2
HR_JOG_GRIPPER_UM = 8
HR_INJECT_PHYSICAL_FAULT = 9

# Pulse codes for HR_INJECT_PHYSICAL_FAULT
FAULT_PULSE_JAM_ON = 1
FAULT_PULSE_JAM_OFF = 2
FAULT_PULSE_THERMAL_HIGH = 3
FAULT_PULSE_THERMAL_NORMAL = 4
FAULT_PULSE_CLEAR_ALL = 5

_FC_COIL = 1
_FC_DISCRETE_IN = 2
_FC_HOLDING_REG = 3
_FC_INPUT_REG = 4
_DEVICE_ID = 1

STATE_TO_CODE: dict[LineState, int] = {state: idx for idx, state in enumerate(LineState)}
CODE_TO_STATE: dict[int, LineState] = {idx: state for state, idx in STATE_TO_CODE.items()}
FAULT_TO_CODE: dict[FaultCode, int] = {fault: idx for idx, fault in enumerate(FaultCode)}
CODE_TO_FAULT: dict[int, FaultCode] = {idx: fault for fault, idx in FAULT_TO_CODE.items()}
CODE_TO_COMMAND: dict[int, StationCommand] = {
    1: StationCommand.INITIALIZE,
    2: StationCommand.HOME,
    3: StationCommand.START,
    4: StationCommand.PAUSE,
    5: StationCommand.RESUME,
    6: StationCommand.STOP,
    7: StationCommand.ENTER_MANUAL_JOG,
    8: StationCommand.RESET,
    9: StationCommand.E_STOP,
}
COMMAND_TO_CODE: dict[StationCommand, int] = {v: k for k, v in CODE_TO_COMMAND.items()}


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _to_u16_twos(val: float) -> int:
    if not math.isfinite(val):
        return 0
    return clamp_i16(val) & 0xFFFF


def _from_u16_twos(val: int) -> int:
    u = int(val) & 0xFFFF
    return u - 0x10000 if u >= 0x8000 else u


class ModbusOtServer:
    """Async Modbus TCP server bidirectionally coupled to PlcRuntime and MuJoCo sensors."""

    def __init__(
        self,
        plc: PlcRuntime,
        host: str = "127.0.0.1",
        port: int = 0,
        sync_interval_s: float = 0.02,
        *,
        drive_plc_scan: bool = False,
    ) -> None:
        self._plc = plc
        self._host = host
        self._requested_port = port
        self._bound_port: int | None = None
        self._sync_interval_s = sync_interval_s
        self._drive_plc_scan = drive_plc_scan

        self._device = SimDevice(
            id=0,
            simdata=(
                [SimData(0, count=8, values=False, datatype=DataType.BITS)],
                [SimData(0, count=12, values=False, datatype=DataType.BITS)],
                [SimData(0, count=16, values=0, datatype=DataType.REGISTERS)],
                [SimData(0, count=32, values=0, datatype=DataType.REGISTERS)],
            ),
        )
        self._server: ModbusTcpServer | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._sync_task: asyncio.Task[None] | None = None

        # Change-tracking shadow state prevents clobbering concurrent OPC-UA / SCADA writes.
        self._last_conv_en = True
        self._last_pusher_cmd = False
        self._last_gripper_close = False
        self._last_speed_sp_mmps = 0
        self._last_jog_arm_raw: tuple[int, ...] = (0, 0, 0, 0, 0, 0)
        self._last_jog_grip_um = 35000

    @property
    def port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("ModbusOtServer has not been started")
        return self._bound_port

    async def start(self) -> int:
        if self._server is not None:
            return self.port

        bind_port = self._requested_port or _find_free_port(self._host)
        self._bound_port = bind_port
        self._server = ModbusTcpServer(self._device, address=(self._host, bind_port))

        ctx = self._server.context
        self._last_conv_en = self._plc.conveyor_enabled
        self._last_pusher_cmd = self._plc.pusher_override
        self._last_speed_sp_mmps = clamp_u16(self._plc.belt_speed_setpoint_mps * 1000.0)
        self._last_jog_arm_raw = tuple(
            _to_u16_twos(rad_to_mrad_i16(v)) for v in self._plc.plant.cfg.home_qpos[:6]
        )
        self._last_jog_grip_um = clamp_u16(self._plc.plant.cfg.gripper_open_pos * 1_000_000.0)

        await ctx.async_setValues(
            _DEVICE_ID,
            _FC_COIL,
            0,
            [self._last_conv_en, self._last_pusher_cmd, False, False, False],
        )
        await ctx.async_setValues(
            _DEVICE_ID,
            _FC_HOLDING_REG,
            HR_BELT_SPEED_SP_MMPS,
            [self._last_speed_sp_mmps, *self._last_jog_arm_raw, self._last_jog_grip_um, 0],
        )
        await self._write_inputs_from_snapshot(self._plc.bus.latest_snapshot())

        self._serve_task = asyncio.create_task(self._server.serve_forever())
        await asyncio.sleep(0.05)
        if self._serve_task.done():
            exc = self._serve_task.exception()
            await self.stop()
            raise RuntimeError(f"ModbusTcpServer failed to bind {self._host}:{bind_port}") from exc

        self._sync_task = asyncio.create_task(self._sync_loop())
        return bind_port

    async def stop(self) -> None:
        if self._sync_task is not None:
            self._sync_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sync_task
            self._sync_task = None
        if self._server is not None:
            await self._server.shutdown()
            self._server = None
        if self._serve_task is not None:
            self._serve_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._serve_task
            self._serve_task = None
        self._bound_port = None

    def _submit_cmd_safe(self, cmd: StationCommand) -> None:
        with contextlib.suppress(queue.Full):
            self._plc.bus.submit_command(ControlCommand(command=cmd, source="modbus"))

    async def _sync_loop(self) -> None:
        while True:
            try:
                await self._ingest_client_writes()
                snap = (
                    self._plc.scan_once(step_plant=True)
                    if self._drive_plc_scan
                    else self._plc.bus.latest_snapshot()
                )
                await self._write_inputs_from_snapshot(snap)
                await self._mirror_plc_setpoints()
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("ModbusOtServer sync cycle error")
            await asyncio.sleep(self._sync_interval_s)

    async def _ingest_client_writes(self) -> None:
        if self._server is None:
            return
        # Process holding registers before coils so physical fault clears run before RESET pulses.
        await self._ingest_holding_registers()
        await self._ingest_coils()

    async def _ingest_coils(self) -> None:
        if self._server is None:
            return
        ctx = self._server.context
        coils = await ctx.async_getValues(_DEVICE_ID, _FC_COIL, 0, 5)
        if not isinstance(coils, list) or len(coils) < 5:
            return

        conv_en = bool(coils[COIL_CONVEYOR_ENABLE])
        if conv_en != self._last_conv_en:
            self._last_conv_en = conv_en
            self._plc.set_conveyor_enable(conv_en)

        pusher_cmd = bool(coils[COIL_PUSHER_CMD])
        if pusher_cmd != self._last_pusher_cmd:
            self._last_pusher_cmd = pusher_cmd
            self._plc.set_pusher_override(pusher_cmd)

        grip_close = bool(coils[COIL_GRIPPER_CLOSE])
        if grip_close != self._last_gripper_close:
            self._last_gripper_close = grip_close
            self._plc.set_jog_targets(gripper_m=0.005 if grip_close else 0.035)

        estop_pulse = bool(coils[COIL_ESTOP_CMD])
        if estop_pulse:
            await ctx.async_setValues(_DEVICE_ID, _FC_COIL, COIL_ESTOP_CMD, [False])
            self._submit_cmd_safe(StationCommand.E_STOP)
            return

        if bool(coils[COIL_FAULT_RESET_PULSE]):
            await ctx.async_setValues(_DEVICE_ID, _FC_COIL, COIL_FAULT_RESET_PULSE, [False])
            self._submit_cmd_safe(StationCommand.RESET)

    async def _ingest_holding_registers(self) -> None:
        if self._server is None:
            return
        ctx = self._server.context
        hrs = await ctx.async_getValues(_DEVICE_ID, _FC_HOLDING_REG, 0, 10)
        if not isinstance(hrs, list) or len(hrs) < 10:
            return

        fault_pulse = int(hrs[HR_INJECT_PHYSICAL_FAULT])
        if fault_pulse != 0:
            await ctx.async_setValues(_DEVICE_ID, _FC_HOLDING_REG, HR_INJECT_PHYSICAL_FAULT, [0])
            self._apply_fault_pulse(fault_pulse)

        cmd_code = int(hrs[HR_STATION_CMD])
        if cmd_code != 0:
            await ctx.async_setValues(_DEVICE_ID, _FC_HOLDING_REG, HR_STATION_CMD, [0])
            cmd = CODE_TO_COMMAND.get(cmd_code)
            if cmd is not None:
                self._submit_cmd_safe(cmd)

        sp_mmps = int(hrs[HR_BELT_SPEED_SP_MMPS])
        if sp_mmps != self._last_speed_sp_mmps:
            self._last_speed_sp_mmps = sp_mmps
            self._plc.set_belt_speed_setpoint(sp_mmps / 1000.0)

        jog_arm_raw = tuple(int(hrs[HR_JOG_JPOS_START + idx]) for idx in range(6))
        if jog_arm_raw != self._last_jog_arm_raw:
            self._last_jog_arm_raw = jog_arm_raw
            jog_arm = tuple(_from_u16_twos(raw) / 1000.0 for raw in jog_arm_raw)
            self._plc.set_jog_targets(arm_rad=jog_arm)

        jog_grip_um = int(hrs[HR_JOG_GRIPPER_UM])
        if jog_grip_um != self._last_jog_grip_um:
            self._last_jog_grip_um = jog_grip_um
            self._plc.set_jog_targets(gripper_m=jog_grip_um / 1_000_000.0)

    async def _mirror_plc_setpoints(self) -> None:
        if self._server is None:
            return
        ctx = self._server.context
        plc_conv = self._plc.conveyor_enabled
        if plc_conv != self._last_conv_en:
            self._last_conv_en = plc_conv
            await ctx.async_setValues(_DEVICE_ID, _FC_COIL, COIL_CONVEYOR_ENABLE, [plc_conv])

        plc_pusher = self._plc.pusher_override
        if plc_pusher != self._last_pusher_cmd:
            self._last_pusher_cmd = plc_pusher
            await ctx.async_setValues(_DEVICE_ID, _FC_COIL, COIL_PUSHER_CMD, [plc_pusher])

        plc_sp = clamp_u16(self._plc.belt_speed_setpoint_mps * 1000.0)
        if plc_sp != self._last_speed_sp_mmps:
            self._last_speed_sp_mmps = plc_sp
            await ctx.async_setValues(_DEVICE_ID, _FC_HOLDING_REG, HR_BELT_SPEED_SP_MMPS, [plc_sp])

    def _apply_fault_pulse(self, code: int) -> None:
        if code == FAULT_PULSE_JAM_ON:
            self._plc.inject_physical_jam(True)
        elif code == FAULT_PULSE_JAM_OFF:
            self._plc.inject_physical_jam(False)
        elif code == FAULT_PULSE_THERMAL_HIGH:
            self._plc.set_thermal_load(4.0)
        elif code == FAULT_PULSE_THERMAL_NORMAL:
            self._plc.set_thermal_load(1.0)
        elif code == FAULT_PULSE_CLEAR_ALL:
            self._plc.inject_physical_jam(False)
            self._plc.set_thermal_load(1.0)

    async def _write_inputs_from_snapshot(self, snap: WorkcellSnapshot) -> None:
        if self._server is None:
            return
        ctx = self._server.context
        s = snap.sensors

        di_bits = [
            s.pe_infeed,
            s.pe_aoi,
            s.pe_reject,
            s.pe_pick,
            (s.touch_finger_n[0] + s.touch_finger_n[1]) > 2.0,
            s.pusher_pos_m >= 0.165,
            snap.safety.guard_closed,
            snap.safety.light_curtain_clear,
            snap.actuators.torque_enable,
        ]
        await ctx.async_setValues(_DEVICE_ID, _FC_DISCRETE_IN, 0, di_bits)

        ir_vals = [
            STATE_TO_CODE[snap.state],
            FAULT_TO_CODE[snap.fault],
            clamp_u16(s.belt_speed_mps * 1000.0),
            _to_u16_twos(s.motor_torque_nm * 100.0),
            clamp_u16(s.motor_current_a * 1000.0),
            _to_u16_twos(s.motor_temp_c * 10.0),
            clamp_u16(s.motor_vibration_mms * 100.0),
            clamp_u16(s.pusher_pos_m * 1000.0),
            clamp_u16(snap.total_parts),
            clamp_u16(snap.good_parts),
            clamp_u16(snap.rejected_parts),
            *(_to_u16_twos(rad_to_mrad_i16(v)) for v in s.arm_qpos_rad[:6]),
            *(_to_u16_twos(v * 100.0) for v in s.arm_torque_nm[:6]),
            clamp_u16(snap.oee * 10000.0),
            _to_u16_twos(snap.anomaly_score * 1000.0),
        ]
        await ctx.async_setValues(_DEVICE_ID, _FC_INPUT_REG, 0, ir_vals)
