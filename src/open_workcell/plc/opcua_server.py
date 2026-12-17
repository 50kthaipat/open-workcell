from __future__ import annotations

import asyncio
import contextlib
import socket
from typing import Any

from asyncua import Server, ua

from open_workcell.core.models import FaultCode, InspectionVerdict, StationCommand
from open_workcell.core.state_machine import InvalidTransitionError
from open_workcell.plc.line_sim import ConveyorLineSimulator


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class OpcUaPlcServer:
    """Async OPC-UA server exposing the Workcell object and writable control nodes."""

    NAMESPACE_URI = "urn:open-workcell:plc"

    def __init__(
        self,
        simulator: ConveyorLineSimulator,
        host: str = "127.0.0.1",
        port: int = 0,
        poll_interval_s: float = 0.02,
    ) -> None:
        self._sim = simulator
        self._host = host
        self._requested_port = port
        self._poll_interval_s = poll_interval_s

        self._server: Server | None = None
        self._endpoint: str | None = None
        self._ns_idx: int = 0
        self._nodes: dict[str, Any] = {}
        self._sync_task: asyncio.Task[None] | None = None

    @property
    def endpoint(self) -> str:
        if self._endpoint is None:
            raise RuntimeError("OpcUaPlcServer has not been started")
        return self._endpoint

    @property
    def namespace_index(self) -> int:
        return self._ns_idx

    async def start(self) -> str:
        if self._server is not None:
            return self.endpoint

        bind_port = self._requested_port or _find_free_port(self._host)
        endpoint = f"opc.tcp://{self._host}:{bind_port}/open-workcell/server/"

        server = Server()
        await server.init()
        server.set_endpoint(endpoint)
        server.set_server_name("Open Workcell PLC")

        self._ns_idx = await server.register_namespace(self.NAMESPACE_URI)
        workcell = await server.nodes.objects.add_object(self._ns_idx, "Workcell")

        snap = self._sim.snapshot()
        self._nodes["State"] = await workcell.add_variable(
            self._ns_idx, "State", snap.state.value, ua.VariantType.String
        )
        self._nodes["FaultCode"] = await workcell.add_variable(
            self._ns_idx, "FaultCode", snap.fault.value, ua.VariantType.String
        )
        self._nodes["ConveyorSpeed"] = await workcell.add_variable(
            self._ns_idx, "ConveyorSpeed", float(snap.conveyor_speed_mps), ua.VariantType.Double
        )
        self._nodes["MotorTempC"] = await workcell.add_variable(
            self._ns_idx, "MotorTempC", float(snap.motor_temp_c), ua.VariantType.Double
        )
        self._nodes["MotorVibrationRms"] = await workcell.add_variable(
            self._ns_idx,
            "MotorVibrationRms",
            float(snap.motor_vibration_rms),
            ua.VariantType.Double,
        )
        self._nodes["MotorCurrentA"] = await workcell.add_variable(
            self._ns_idx, "MotorCurrentA", float(snap.motor_current_a), ua.VariantType.Double
        )
        self._nodes["TotalParts"] = await workcell.add_variable(
            self._ns_idx, "TotalParts", int(snap.total_parts), ua.VariantType.Int64
        )
        self._nodes["GoodParts"] = await workcell.add_variable(
            self._ns_idx, "GoodParts", int(snap.good_parts), ua.VariantType.Int64
        )
        self._nodes["RejectedParts"] = await workcell.add_variable(
            self._ns_idx, "RejectedParts", int(snap.rejected_parts), ua.VariantType.Int64
        )
        self._nodes["DiverterActive"] = await workcell.add_variable(
            self._ns_idx, "DiverterActive", bool(snap.diverter_active), ua.VariantType.Boolean
        )

        reject_node = await workcell.add_variable(
            self._ns_idx, "RejectTrigger", False, ua.VariantType.Boolean
        )
        await reject_node.set_writable()
        self._nodes["RejectTrigger"] = reject_node

        cmd_node = await workcell.add_variable(
            self._ns_idx, "Command", "", ua.VariantType.String
        )
        await cmd_node.set_writable()
        self._nodes["Command"] = cmd_node

        await server.start()
        self._server = server
        self._endpoint = endpoint
        self._sync_task = asyncio.create_task(self._sync_loop())
        return endpoint

    async def stop(self) -> None:
        if self._sync_task is not None:
            self._sync_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sync_task
            self._sync_task = None

        if self._server is not None:
            await self._server.stop()
            self._server = None
        self._endpoint = None

    async def _sync_loop(self) -> None:
        while True:
            await self._process_client_writes()
            self._sim.step(self._poll_interval_s)
            await self._write_nodes_from_sim()
            await asyncio.sleep(self._poll_interval_s)

    async def _process_client_writes(self) -> None:
        cmd_raw = str(await self._nodes["Command"].read_value()).strip()
        if cmd_raw:
            await self._nodes["Command"].write_value("", ua.VariantType.String)
            try:
                cmd = StationCommand(cmd_raw)
                fault = (
                    FaultCode.CONVEYOR_JAM
                    if cmd == StationCommand.TRIGGER_FAULT
                    else FaultCode.NONE
                )
                self._sim.apply_command(cmd, fault=fault)
            except (ValueError, InvalidTransitionError):
                pass

        reject_trigger = bool(await self._nodes["RejectTrigger"].read_value())
        if reject_trigger:
            await self._nodes["RejectTrigger"].write_value(False, ua.VariantType.Boolean)
            self._sim.record_inspection(InspectionVerdict.REJECT_SCRATCH)

    async def _write_nodes_from_sim(self) -> None:
        snap = self._sim.snapshot()
        await self._nodes["State"].write_value(snap.state.value, ua.VariantType.String)
        await self._nodes["FaultCode"].write_value(snap.fault.value, ua.VariantType.String)
        await self._nodes["ConveyorSpeed"].write_value(
            float(snap.conveyor_speed_mps), ua.VariantType.Double
        )
        await self._nodes["MotorTempC"].write_value(
            float(snap.motor_temp_c), ua.VariantType.Double
        )
        await self._nodes["MotorVibrationRms"].write_value(
            float(snap.motor_vibration_rms), ua.VariantType.Double
        )
        await self._nodes["MotorCurrentA"].write_value(
            float(snap.motor_current_a), ua.VariantType.Double
        )
        await self._nodes["TotalParts"].write_value(int(snap.total_parts), ua.VariantType.Int64)
        await self._nodes["GoodParts"].write_value(int(snap.good_parts), ua.VariantType.Int64)
        await self._nodes["RejectedParts"].write_value(
            int(snap.rejected_parts), ua.VariantType.Int64
        )
        await self._nodes["DiverterActive"].write_value(
            bool(snap.diverter_active), ua.VariantType.Boolean
        )
