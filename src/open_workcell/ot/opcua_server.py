from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import queue
import socket
from typing import Any

from asyncua import ua
from asyncua.common.methods import uamethod
from asyncua.server.server import Server

from open_workcell.core.models import ControlCommand, StationCommand, WorkcellSnapshot
from open_workcell.plc.runtime import PlcRuntime

_LOGGER = logging.getLogger(__name__)

_NODE_SPEED_SP = "Conveyor.SpeedSetpointMps"
_NODE_PUSHER_CMD = "Conveyor.RejectPusherCmd"
_NODE_INJECT_JAM = "Conveyor.InjectPhysicalJam"
_NODE_THERMAL_MULT = "Conveyor.ThermalLoadMultiplier"

_ALLOWED_OPERATOR_COMMANDS = frozenset(
    {
        StationCommand.INITIALIZE,
        StationCommand.HOME,
        StationCommand.START,
        StationCommand.PAUSE,
        StationCommand.RESUME,
        StationCommand.STOP,
        StationCommand.ENTER_MANUAL_JOG,
        StationCommand.RESET,
        StationCommand.E_STOP,
    }
)


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class OpcUaOtServer:
    """Async OPC-UA server exposing Workcell/{Conveyor,Robot,Safety,OEE} nodes & methods."""

    NAMESPACE_URI = "urn:open-workcell:v2"

    def __init__(
        self,
        plc: PlcRuntime,
        host: str = "127.0.0.1",
        port: int = 0,
        sync_interval_s: float = 0.05,
        *,
        drive_plc_scan: bool = False,
    ) -> None:
        self._plc = plc
        self._host = host
        self._requested_port = port
        self._sync_interval_s = sync_interval_s
        self._drive_plc_scan = drive_plc_scan

        self._server: Server | None = None
        self._endpoint: str | None = None
        self._ns_idx = 0
        self._nodes: dict[str, Any] = {}
        self._sync_task: asyncio.Task[None] | None = None
        self._io_lock = asyncio.Lock()

        self._last_sp = 0.0
        self._last_pusher = False
        self._last_jam = False
        self._last_thermal_mult = 1.0

    @property
    def endpoint(self) -> str:
        if self._endpoint is None:
            raise RuntimeError("OpcUaOtServer has not been started")
        return self._endpoint

    def _submit_cmd_safe(self, cmd: StationCommand) -> bool:
        try:
            self._plc.bus.submit_command(ControlCommand(command=cmd, source="opcua"))
        except queue.Full:
            return False
        return True

    async def start(self) -> str:
        if self._server is not None:
            return self.endpoint

        bind_port = self._requested_port or _find_free_port(self._host)
        endpoint = f"opc.tcp://{self._host}:{bind_port}/open-workcell/server/"

        server = Server()
        await server.init()
        server.set_endpoint(endpoint)
        server.set_server_name("Open Workcell v2 OT Server")

        self._ns_idx = await server.register_namespace(self.NAMESPACE_URI)
        workcell = await server.nodes.objects.add_object(self._ns_idx, "Workcell")

        await self._build_conveyor_folder(workcell)
        await self._build_robot_folder(workcell)
        await self._build_safety_folder(workcell)
        await self._build_oee_folder(workcell)

        await server.start()
        self._server = server
        self._endpoint = endpoint
        await self._write_nodes_from_snapshot(self._plc.bus.latest_snapshot())
        self._sync_task = asyncio.create_task(self._sync_loop())
        return endpoint

    async def _build_conveyor_folder(self, workcell: Any) -> None:
        ns = self._ns_idx
        conv = await workcell.add_object(ns, "Conveyor")
        self._last_sp = float(self._plc.belt_speed_setpoint_mps)
        sp = await conv.add_variable(ns, "SpeedSetpointMps", self._last_sp, ua.VariantType.Double)
        await sp.set_writable()
        self._nodes[_NODE_SPEED_SP] = sp

        self._last_pusher = bool(self._plc.pusher_override)
        pusher_cmd = await conv.add_variable(
            ns, "RejectPusherCmd", self._last_pusher, ua.VariantType.Boolean
        )
        await pusher_cmd.set_writable()
        self._nodes[_NODE_PUSHER_CMD] = pusher_cmd

        self._last_jam = bool(self._plc.jam_injected)
        jam_cmd = await conv.add_variable(
            ns, "InjectPhysicalJam", self._last_jam, ua.VariantType.Boolean
        )
        await jam_cmd.set_writable()
        self._nodes[_NODE_INJECT_JAM] = jam_cmd

        self._last_thermal_mult = float(self._plc.thermal_load_multiplier)
        thermal_cmd = await conv.add_variable(
            ns, "ThermalLoadMultiplier", self._last_thermal_mult, ua.VariantType.Double
        )
        await thermal_cmd.set_writable()
        self._nodes[_NODE_THERMAL_MULT] = thermal_cmd

        for name in (
            "ActualSpeedMps",
            "MotorTorqueNm",
            "MotorCurrentA",
            "MotorTempC",
            "MotorVibrationMms",
            "RejectPusherPosM",
        ):
            self._nodes[f"Conveyor.{name}"] = await conv.add_variable(
                ns, name, 0.0, ua.VariantType.Double
            )
        for name in ("PhotoeyeInfeed", "PhotoeyeAoi", "PhotoeyeReject", "PhotoeyePick"):
            self._nodes[f"Conveyor.{name}"] = await conv.add_variable(
                ns, name, False, ua.VariantType.Boolean
            )

    async def _build_robot_folder(self, workcell: Any) -> None:
        ns = self._ns_idx
        robot = await workcell.add_object(ns, "Robot")
        for name in ("JointPosRad", "JointVelRadS", "JointTorqueNm", "TcpPoseM"):
            self._nodes[f"Robot.{name}"] = await robot.add_variable(
                ns, name, [0.0] * 6, ua.VariantType.Double
            )
        self._nodes["Robot.GripperPosM"] = await robot.add_variable(
            ns, "GripperPosM", 0.035, ua.VariantType.Double
        )

    async def _build_safety_folder(self, workcell: Any) -> None:
        ns = self._ns_idx
        safety = await workcell.add_object(ns, "Safety")
        self._nodes["Safety.State"] = await safety.add_variable(
            ns, "State", "INIT", ua.VariantType.String
        )
        self._nodes["Safety.FaultCode"] = await safety.add_variable(
            ns, "FaultCode", "NONE", ua.VariantType.String
        )
        for name in ("EstopActive", "GuardClosed", "LightCurtainClear", "TorqueEnabled"):
            self._nodes[f"Safety.{name}"] = await safety.add_variable(
                ns, name, False, ua.VariantType.Boolean
            )

        @uamethod
        def send_command(_parent: Any, cmd_str: str) -> bool:
            try:
                cmd = StationCommand(str(cmd_str).strip())
            except ValueError:
                return False
            if cmd not in _ALLOWED_OPERATOR_COMMANDS:
                return False
            return self._submit_cmd_safe(cmd)

        @uamethod
        def trigger_estop(_parent: Any) -> bool:
            return self._submit_cmd_safe(StationCommand.E_STOP)

        @uamethod
        async def reset_safety(_parent: Any) -> bool:
            async with self._io_lock:
                await self._ingest_client_writes_locked()
            return self._submit_cmd_safe(StationCommand.RESET)

        await safety.add_method(
            ns,
            "SendCommand",
            send_command,
            [ua.VariantType.String],
            [ua.VariantType.Boolean],
        )
        await safety.add_method(ns, "TriggerEstop", trigger_estop, [], [ua.VariantType.Boolean])
        await safety.add_method(ns, "ResetSafety", reset_safety, [], [ua.VariantType.Boolean])

    async def _build_oee_folder(self, workcell: Any) -> None:
        ns = self._ns_idx
        oee = await workcell.add_object(ns, "OEE")
        self._nodes["OEE.Oee"] = await oee.add_variable(ns, "Oee", 0.0, ua.VariantType.Double)
        self._nodes["OEE.AnomalyScore"] = await oee.add_variable(
            ns, "AnomalyScore", 0.0, ua.VariantType.Double
        )
        self._nodes["OEE.IsAnomaly"] = await oee.add_variable(
            ns, "IsAnomaly", False, ua.VariantType.Boolean
        )
        for name in ("TotalParts", "GoodParts", "RejectedParts"):
            self._nodes[f"OEE.{name}"] = await oee.add_variable(ns, name, 0, ua.VariantType.Int64)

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
            try:
                async with self._io_lock:
                    await self._ingest_client_writes_locked()
                    snap = (
                        self._plc.scan_once(step_plant=True)
                        if self._drive_plc_scan
                        else self._plc.bus.latest_snapshot()
                    )
                    await self._write_nodes_from_snapshot(snap)
                    await self._mirror_plc_setpoints_locked()
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("OpcUaOtServer sync cycle error")
            await asyncio.sleep(self._sync_interval_s)

    async def _ingest_client_writes_locked(self) -> None:
        sp = float(await self._nodes[_NODE_SPEED_SP].read_value())
        if math.isfinite(sp) and abs(sp - self._last_sp) > 1e-6:
            self._last_sp = sp
            self._plc.set_belt_speed_setpoint(sp)

        pusher = bool(await self._nodes[_NODE_PUSHER_CMD].read_value())
        if pusher != self._last_pusher:
            self._last_pusher = pusher
            self._plc.set_pusher_override(pusher)

        jam = bool(await self._nodes[_NODE_INJECT_JAM].read_value())
        if jam != self._last_jam:
            self._last_jam = jam
            self._plc.inject_physical_jam(jam)

        thermal = float(await self._nodes[_NODE_THERMAL_MULT].read_value())
        if math.isfinite(thermal) and abs(thermal - self._last_thermal_mult) > 1e-6:
            self._last_thermal_mult = thermal
            self._plc.set_thermal_load(thermal)

    async def _mirror_plc_setpoints_locked(self) -> None:
        plc_sp = float(self._plc.belt_speed_setpoint_mps)
        if abs(plc_sp - self._last_sp) > 1e-6:
            self._last_sp = plc_sp
            await self._nodes[_NODE_SPEED_SP].write_value(plc_sp, ua.VariantType.Double)

        plc_pusher = bool(self._plc.pusher_override)
        if plc_pusher != self._last_pusher:
            self._last_pusher = plc_pusher
            await self._nodes[_NODE_PUSHER_CMD].write_value(plc_pusher, ua.VariantType.Boolean)

        plc_jam = bool(self._plc.jam_injected)
        if plc_jam != self._last_jam:
            self._last_jam = plc_jam
            await self._nodes[_NODE_INJECT_JAM].write_value(plc_jam, ua.VariantType.Boolean)

        plc_thermal = float(self._plc.thermal_load_multiplier)
        if abs(plc_thermal - self._last_thermal_mult) > 1e-6:
            self._last_thermal_mult = plc_thermal
            await self._nodes[_NODE_THERMAL_MULT].write_value(plc_thermal, ua.VariantType.Double)

    async def _write_nodes_from_snapshot(self, snap: WorkcellSnapshot) -> None:
        s = snap.sensors
        await self._nodes["Conveyor.ActualSpeedMps"].write_value(
            float(s.belt_speed_mps), ua.VariantType.Double
        )
        await self._nodes["Conveyor.MotorTorqueNm"].write_value(
            float(s.motor_torque_nm), ua.VariantType.Double
        )
        await self._nodes["Conveyor.MotorCurrentA"].write_value(
            float(s.motor_current_a), ua.VariantType.Double
        )
        await self._nodes["Conveyor.MotorTempC"].write_value(
            float(s.motor_temp_c), ua.VariantType.Double
        )
        await self._nodes["Conveyor.MotorVibrationMms"].write_value(
            float(s.motor_vibration_mms), ua.VariantType.Double
        )
        await self._nodes["Conveyor.RejectPusherPosM"].write_value(
            float(s.pusher_pos_m), ua.VariantType.Double
        )
        await self._nodes["Conveyor.PhotoeyeInfeed"].write_value(
            bool(s.pe_infeed), ua.VariantType.Boolean
        )
        await self._nodes["Conveyor.PhotoeyeAoi"].write_value(
            bool(s.pe_aoi), ua.VariantType.Boolean
        )
        await self._nodes["Conveyor.PhotoeyeReject"].write_value(
            bool(s.pe_reject), ua.VariantType.Boolean
        )
        await self._nodes["Conveyor.PhotoeyePick"].write_value(
            bool(s.pe_pick), ua.VariantType.Boolean
        )

        await self._nodes["Robot.JointPosRad"].write_value(list(s.arm_qpos_rad[:6]))
        await self._nodes["Robot.JointVelRadS"].write_value(list(s.arm_qvel_rads[:6]))
        await self._nodes["Robot.JointTorqueNm"].write_value(list(s.arm_torque_nm[:6]))
        await self._nodes["Robot.TcpPoseM"].write_value(list(s.tcp_pose_m[:6]))
        await self._nodes["Robot.GripperPosM"].write_value(
            float(s.gripper_qpos_m[0]), ua.VariantType.Double
        )

        await self._nodes["Safety.State"].write_value(snap.state.value, ua.VariantType.String)
        await self._nodes["Safety.FaultCode"].write_value(snap.fault.value, ua.VariantType.String)
        await self._nodes["Safety.EstopActive"].write_value(
            snap.state.value == "E_STOP", ua.VariantType.Boolean
        )
        await self._nodes["Safety.GuardClosed"].write_value(
            bool(snap.safety.guard_closed), ua.VariantType.Boolean
        )
        await self._nodes["Safety.LightCurtainClear"].write_value(
            bool(snap.safety.light_curtain_clear), ua.VariantType.Boolean
        )
        await self._nodes["Safety.TorqueEnabled"].write_value(
            bool(snap.actuators.torque_enable), ua.VariantType.Boolean
        )

        await self._nodes["OEE.Oee"].write_value(float(snap.oee), ua.VariantType.Double)
        await self._nodes["OEE.AnomalyScore"].write_value(
            float(snap.anomaly_score), ua.VariantType.Double
        )
        await self._nodes["OEE.IsAnomaly"].write_value(
            bool(snap.is_anomaly), ua.VariantType.Boolean
        )
        await self._nodes["OEE.TotalParts"].write_value(int(snap.total_parts), ua.VariantType.Int64)
        await self._nodes["OEE.GoodParts"].write_value(int(snap.good_parts), ua.VariantType.Int64)
        await self._nodes["OEE.RejectedParts"].write_value(
            int(snap.rejected_parts), ua.VariantType.Int64
        )
