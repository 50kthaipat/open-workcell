from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

import typer
from asyncua import ua
from asyncua.client.client import Client
from pymodbus.client import AsyncModbusTcpClient

from open_workcell.core.models import FaultCode, LineState
from open_workcell.ot import (
    CODE_TO_FAULT,
    CODE_TO_STATE,
    COIL_ESTOP_CMD,
    COIL_FAULT_RESET_PULSE,
    HR_INJECT_PHYSICAL_FAULT,
    IR_BELT_SPEED_MMPS,
    IR_FAULT_CODE,
    IR_MOTOR_CURRENT_MA,
    IR_MOTOR_TEMP_DXC,
    IR_STATE_CODE,
    OpcUaOtServer,
)

fault_app = typer.Typer(
    name="fault",
    help="Inject, clear, or inspect physical workcell faults over live Modbus TCP or OPC-UA.",
    no_args_is_help=True,
)

TransportKind = Literal["modbus", "opcua"]
FaultKind = Literal["jam", "overheat", "estop"]
ClearKind = Literal["jam", "overheat", "reset", "all"]


def _resolve_port(via: TransportKind, port: int | None) -> int:
    if port is not None:
        return port
    return 5020 if via == "modbus" else 4840


async def inject_fault_modbus(host: str, port: int, kind: FaultKind) -> None:
    client = AsyncModbusTcpClient(host, port=port)
    if not await client.connect():
        raise ConnectionError(f"Failed to connect to Modbus TCP server at {host}:{port}")
    try:
        if kind == "jam":
            await client.write_register(HR_INJECT_PHYSICAL_FAULT, 1)
        elif kind == "overheat":
            await client.write_register(HR_INJECT_PHYSICAL_FAULT, 3)
        elif kind == "estop":
            await client.write_coil(COIL_ESTOP_CMD, True)
    finally:
        client.close()


async def clear_fault_modbus(host: str, port: int, kind: ClearKind) -> None:
    client = AsyncModbusTcpClient(host, port=port)
    if not await client.connect():
        raise ConnectionError(f"Failed to connect to Modbus TCP server at {host}:{port}")
    try:
        if kind in ("jam", "all"):
            await client.write_register(HR_INJECT_PHYSICAL_FAULT, 2)
        if kind in ("overheat", "all"):
            await client.write_register(HR_INJECT_PHYSICAL_FAULT, 4)
        if kind in ("reset", "all"):
            await client.write_coil(COIL_FAULT_RESET_PULSE, True)
    finally:
        client.close()


async def read_status_modbus(host: str, port: int) -> dict[str, Any]:
    client = AsyncModbusTcpClient(host, port=port)
    if not await client.connect():
        raise ConnectionError(f"Failed to connect to Modbus TCP server at {host}:{port}")
    try:
        ir = await client.read_input_registers(0, count=8)
        if ir.isError():
            raise RuntimeError("Modbus read_input_registers failed")
        regs = ir.registers
        temp_raw = regs[IR_MOTOR_TEMP_DXC]
        temp_signed = temp_raw - 0x10000 if temp_raw >= 0x8000 else temp_raw
        return {
            "via": "modbus",
            "state": CODE_TO_STATE.get(regs[IR_STATE_CODE], LineState.INIT).value,
            "fault": CODE_TO_FAULT.get(regs[IR_FAULT_CODE], FaultCode.NONE).value,
            "belt_speed_mps": round(regs[IR_BELT_SPEED_MMPS] / 1000.0, 4),
            "motor_current_a": round(regs[IR_MOTOR_CURRENT_MA] / 1000.0, 4),
            "motor_temp_c": round(temp_signed / 10.0, 2),
        }
    finally:
        client.close()


async def inject_fault_opcua(host: str, port: int, kind: FaultKind) -> None:
    url = f"opc.tcp://{host}:{port}/open-workcell/server/"
    async with Client(url=url) as client:
        ns = await client.get_namespace_index(OpcUaOtServer.NAMESPACE_URI)
        workcell = await client.nodes.objects.get_child([f"{ns}:Workcell"])
        if kind == "jam":
            conv = await workcell.get_child([f"{ns}:Conveyor"])
            node = await conv.get_child([f"{ns}:InjectPhysicalJam"])
            await node.write_value(True, ua.VariantType.Boolean)
        elif kind == "overheat":
            conv = await workcell.get_child([f"{ns}:Conveyor"])
            node = await conv.get_child([f"{ns}:ThermalLoadMultiplier"])
            await node.write_value(4.0, ua.VariantType.Double)
        elif kind == "estop":
            safety = await workcell.get_child([f"{ns}:Safety"])
            method = await safety.get_child([f"{ns}:TriggerEstop"])
            await safety.call_method(method)


async def clear_fault_opcua(host: str, port: int, kind: ClearKind) -> None:
    url = f"opc.tcp://{host}:{port}/open-workcell/server/"
    async with Client(url=url) as client:
        ns = await client.get_namespace_index(OpcUaOtServer.NAMESPACE_URI)
        workcell = await client.nodes.objects.get_child([f"{ns}:Workcell"])
        conv = await workcell.get_child([f"{ns}:Conveyor"])
        if kind in ("jam", "all"):
            node = await conv.get_child([f"{ns}:InjectPhysicalJam"])
            await node.write_value(False, ua.VariantType.Boolean)
        if kind in ("overheat", "all"):
            node = await conv.get_child([f"{ns}:ThermalLoadMultiplier"])
            await node.write_value(1.0, ua.VariantType.Double)
        if kind in ("reset", "all"):
            safety = await workcell.get_child([f"{ns}:Safety"])
            method = await safety.get_child([f"{ns}:ResetSafety"])
            await safety.call_method(method)


async def read_status_opcua(host: str, port: int) -> dict[str, Any]:
    url = f"opc.tcp://{host}:{port}/open-workcell/server/"
    async with Client(url=url) as client:
        ns = await client.get_namespace_index(OpcUaOtServer.NAMESPACE_URI)
        workcell = await client.nodes.objects.get_child([f"{ns}:Workcell"])
        conv = await workcell.get_child([f"{ns}:Conveyor"])
        safety = await workcell.get_child([f"{ns}:Safety"])
        state = str(await (await safety.get_child([f"{ns}:State"])).read_value())
        fault = str(await (await safety.get_child([f"{ns}:FaultCode"])).read_value())
        speed = float(await (await conv.get_child([f"{ns}:ActualSpeedMps"])).read_value())
        current = float(await (await conv.get_child([f"{ns}:MotorCurrentA"])).read_value())
        temp = float(await (await conv.get_child([f"{ns}:MotorTempC"])).read_value())
        return {
            "via": "opcua",
            "state": state,
            "fault": fault,
            "belt_speed_mps": round(speed, 4),
            "motor_current_a": round(current, 4),
            "motor_temp_c": round(temp, 2),
        }


@fault_app.command("inject")
def inject_cmd(
    kind: str = typer.Argument(..., help="Fault to inject: jam | overheat | estop"),
    via: str = typer.Option("modbus", "--via", help="OT protocol: modbus | opcua"),
    host: str = typer.Option("127.0.0.1", "--host", help="OT server host."),
    port: int | None = typer.Option(None, "--port", help="OT server port."),
) -> None:
    """Inject a physical plant fault or E-Stop over live Modbus TCP or OPC-UA."""
    if kind not in ("jam", "overheat", "estop"):
        typer.echo(f"Unsupported fault kind: {kind}", err=True)
        raise typer.Exit(code=2)
    if via not in ("modbus", "opcua"):
        typer.echo(f"Unsupported transport: {via}", err=True)
        raise typer.Exit(code=2)

    resolved_port = _resolve_port(via, port)  # type: ignore[arg-type]
    coro = (
        inject_fault_modbus(host, resolved_port, kind)  # type: ignore[arg-type]
        if via == "modbus"
        else inject_fault_opcua(host, resolved_port, kind)  # type: ignore[arg-type]
    )
    asyncio.run(coro)
    typer.echo(f"Injected {kind} via {via} ({host}:{resolved_port})")


@fault_app.command("clear")
def clear_cmd(
    kind: str = typer.Argument("all", help="What to clear: jam | overheat | reset | all"),
    via: str = typer.Option("modbus", "--via", help="OT protocol: modbus | opcua"),
    host: str = typer.Option("127.0.0.1", "--host", help="OT server host."),
    port: int | None = typer.Option(None, "--port", help="OT server port."),
) -> None:
    """Clear an injected physical fault and/or pulse PLC safety reset."""
    if kind not in ("jam", "overheat", "reset", "all"):
        typer.echo(f"Unsupported clear target: {kind}", err=True)
        raise typer.Exit(code=2)
    if via not in ("modbus", "opcua"):
        typer.echo(f"Unsupported transport: {via}", err=True)
        raise typer.Exit(code=2)

    resolved_port = _resolve_port(via, port)  # type: ignore[arg-type]
    coro = (
        clear_fault_modbus(host, resolved_port, kind)  # type: ignore[arg-type]
        if via == "modbus"
        else clear_fault_opcua(host, resolved_port, kind)  # type: ignore[arg-type]
    )
    asyncio.run(coro)
    typer.echo(f"Cleared {kind} via {via} ({host}:{resolved_port})")


@fault_app.command("status")
def status_cmd(
    via: str = typer.Option("modbus", "--via", help="OT protocol: modbus | opcua"),
    host: str = typer.Option("127.0.0.1", "--host", help="OT server host."),
    port: int | None = typer.Option(None, "--port", help="OT server port."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Read live physical workcell state and motor telemetry over Modbus TCP or OPC-UA."""
    if via not in ("modbus", "opcua"):
        typer.echo(f"Unsupported transport: {via}", err=True)
        raise typer.Exit(code=2)

    resolved_port = _resolve_port(via, port)  # type: ignore[arg-type]
    coro = (
        read_status_modbus(host, resolved_port)
        if via == "modbus"
        else read_status_opcua(host, resolved_port)
    )
    payload = asyncio.run(coro)
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(
            f"[{payload['via']}] state={payload['state']} fault={payload['fault']} "
            f"speed={payload['belt_speed_mps']:.3f} m/s current={payload['motor_current_a']:.2f} A "
            f"temp={payload['motor_temp_c']:.1f} C"
        )
