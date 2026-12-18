from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from open_workcell.core.models import (
    ControlCommand,
    FaultCode,
    InspectionVerdict,
    LineState,
    StationCommand,
    WorkcellSnapshot,
)
from open_workcell.iiot import EdgeGateway, EdgeGatewayConfig
from open_workcell.ot import ModbusOtServer, OpcUaOtServer
from open_workcell.plc import PlcConfig, PlcRuntime
from open_workcell.robotics.spec import WorkcellConfig, workpiece_joint_name
from open_workcell.runtime import PhysicsPlant
from open_workcell.vision import (
    AoiConfig,
    AoiDetection,
    WorkcellAoiInspector,
    apply_workpiece_defect_appearance,
)

_LOGGER = logging.getLogger(__name__)

_OVERVIEW_CAMERA_WIDTH = 640
_OVERVIEW_CAMERA_HEIGHT = 360
_JOG_DEADMAN_TIMEOUT_S = 0.15
_CAMERA_CACHE_TTL_S = 0.15


@dataclass(frozen=True, slots=True)
class StackConfig:
    host: str = "127.0.0.1"
    modbus_port: int = 5020
    opcua_port: int = 4840
    mqtt_host: str = "127.0.0.1"
    mqtt_port: int = 1883
    studio_port: int = 8080
    enable_ot_servers: bool = True
    enable_mqtt: bool = False
    db_path: str | Path = ":memory:"
    scan_interval_s: float = 0.02
    initial_state: LineState = LineState.IDLE


class WorkcellStack:
    """Single-authority live runtime uniting MuJoCo plant, PLC, OT servers, EdgeGateway, and AOI."""

    def __init__(self, config: StackConfig | None = None) -> None:
        self._cfg = config or StackConfig()
        self._wcfg = WorkcellConfig()
        self._plant = PhysicsPlant(config=self._wcfg)
        self._plc = PlcRuntime(
            self._plant,
            PlcConfig(scan_dt_s=self._cfg.scan_interval_s),
            initial_state=self._cfg.initial_state,
        )
        self._edge = EdgeGateway(
            self._plc,
            EdgeGatewayConfig(
                broker_host=self._cfg.mqtt_host,
                broker_port=self._cfg.mqtt_port,
                db_path=self._cfg.db_path,
                enable_mqtt=self._cfg.enable_mqtt,
            ),
        )
        self._aoi = WorkcellAoiInspector(self._wcfg, AoiConfig(width=320, height=240))
        self._modbus: ModbusOtServer | None = None
        self._opcua: OpcUaOtServer | None = None
        self._scan_task: asyncio.Task[None] | None = None
        self._running = False
        self._executors_shutdown = False

        self._sim_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workcell-sim")
        self._render_lock = threading.Lock()
        self._render_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mujoco-render"
        )
        self._overview_renderer: mujoco.Renderer | None = None
        self._overview_cam = mujoco.MjvCamera()
        self._overview_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._overview_cam.lookat[:] = [0.28, 0.04, 0.34]
        self._overview_cam.distance = 1.48
        self._overview_cam.azimuth = 138.0
        self._overview_cam.elevation = -28.0
        self._overview_opt = mujoco.MjvOption()
        self._overview_opt.geomgroup[3] = 0
        self._overview_opt.geomgroup[4] = 0
        self._overview_opt.sitegroup[:] = 0
        self._overview_opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

        self._state_lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=300)
        self._last_aoi = AoiDetection(found=False, reason="standby")
        self._acked_alarm_codes: set[str] = set()
        self._jog_deadman_active = False
        self._jog_deadman_deadline = 0.0
        self._was_manual_jog = False
        self._saved_auto_speed_mps: float | None = None
        self._modbus_bound_port: int | None = None
        self._opcua_endpoint: str | None = None
        self._aoi_cache: tuple[float, bytes] = (0.0, b"")
        self._overview_cache: tuple[float, bytes] = (0.0, b"")

    @property
    def config(self) -> StackConfig:
        return self._cfg

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def plant(self) -> PhysicsPlant:
        return self._plant

    @property
    def plc(self) -> PlcRuntime:
        return self._plc

    @property
    def edge(self) -> EdgeGateway:
        return self._edge

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        try:
            self._edge.start()

            if self._cfg.enable_ot_servers:
                self._modbus = ModbusOtServer(
                    self._plc,
                    host=self._cfg.host,
                    port=self._cfg.modbus_port,
                    sync_interval_s=0.02,
                    drive_plc_scan=False,
                )
                self._modbus_bound_port = await self._modbus.start()

                self._opcua = OpcUaOtServer(
                    self._plc,
                    host=self._cfg.host,
                    port=self._cfg.opcua_port,
                    sync_interval_s=0.05,
                    drive_plc_scan=False,
                )
                self._opcua_endpoint = await self._opcua.start()

            self._scan_task = asyncio.create_task(self._scan_loop())
        except Exception:
            await self.stop()
            raise

    def _close_renderers_sync(self) -> None:
        with self._render_lock:
            self._aoi.close()
            if self._overview_renderer is not None:
                self._overview_renderer.close()
                self._overview_renderer = None

    async def stop(self) -> None:
        self._running = False
        if self._scan_task is not None:
            self._scan_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._scan_task
            self._scan_task = None
        if self._opcua is not None:
            await self._opcua.stop()
            self._opcua = None
            self._opcua_endpoint = None
        if self._modbus is not None:
            await self._modbus.stop()
            self._modbus = None
            self._modbus_bound_port = None
        self._edge.stop()
        if not self._executors_shutdown:
            self._executors_shutdown = True
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._render_executor, self._close_renderers_sync)
            self._render_executor.shutdown(wait=True)
            self._sim_executor.shutdown(wait=True)

    def _scan_step_sync(self) -> None:
        self._enforce_jog_deadman()
        snap = self._plc.scan_once(step_plant=True)
        self._enforce_jog_deadman()
        self._recycle_workpiece_if_past_end()
        oee_snap, pdm_res = self._edge.process_snapshot(snap)
        self._record_telemetry(snap, oee_snap.model_dump(), pdm_res.predictive_warning)

    async def _scan_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            try:
                await loop.run_in_executor(self._sim_executor, self._scan_step_sync)
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("WorkcellStack scan tick failed")
            await asyncio.sleep(self._cfg.scan_interval_s)

    def _enforce_jog_deadman(self) -> None:
        now = time.monotonic()
        in_manual = self._plc.state == LineState.MANUAL_JOG
        restore_speed: float | None = None
        force_manual_stop = False
        exited_manual = False

        with self._state_lock:
            if in_manual:
                if not self._was_manual_jog:
                    self._was_manual_jog = True
                    self._saved_auto_speed_mps = self._plc.belt_speed_setpoint_mps
                if (not self._jog_deadman_active) or (now > self._jog_deadman_deadline):
                    self._jog_deadman_active = False
                    force_manual_stop = True
            elif self._was_manual_jog:
                self._was_manual_jog = False
                self._jog_deadman_active = False
                restore_speed = self._saved_auto_speed_mps
                self._saved_auto_speed_mps = None
                exited_manual = True

        if force_manual_stop:
            self._plc.set_conveyor_enable(False)
            self._plc.set_pusher_override(False)
        elif exited_manual:
            self._plc.set_pusher_override(False)
            if restore_speed is not None:
                self._plc.set_belt_speed_setpoint(restore_speed)
            self._plc.set_conveyor_enable(True)

    def _recycle_workpiece_if_past_end(self) -> None:
        if self._plc.state != LineState.AUTO_RUN:
            return
        with self._plant.locked_model_data() as (model, data):
            qpos = data.joint(workpiece_joint_name(0)).qpos
            if float(qpos[1]) > self._wcfg.conveyor_pick_y + 0.14 or float(qpos[2]) < 0.10:
                spawn_z = self._wcfg.conveyor_top_z + self._wcfg.workpiece_half_size[2] + 0.001
                qpos[:] = [
                    self._wcfg.conveyor_x,
                    self._wcfg.conveyor_infeed_y,
                    spawn_z,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                data.joint(workpiece_joint_name(0)).qvel[:] = 0.0
                mujoco.mj_forward(model, data)

    def _active_alarm_codes(self, snap: WorkcellSnapshot, pdm_warning: bool) -> set[str]:
        codes: set[str] = set()
        if snap.state == LineState.E_STOP:
            codes.add("E_STOP_ACTIVE")
        elif snap.fault != FaultCode.NONE:
            codes.add(snap.fault.value)
        if pdm_warning:
            codes.add("PREDICTIVE_WARNING")
        return codes

    def _record_telemetry(
        self,
        snap: WorkcellSnapshot,
        oee_dict: dict[str, Any],
        pdm_warning: bool,
    ) -> None:
        point = {
            "t": round(snap.sensors.sim_time_s, 3),
            "temp_c": round(snap.sensors.motor_temp_c, 2),
            "vib_mms": round(snap.sensors.motor_vibration_mms, 3),
            "current_a": round(snap.sensors.motor_current_a, 3),
            "torque_nm": round(snap.sensors.motor_torque_nm, 3),
            "speed_mmps": round(snap.sensors.belt_speed_mps * 1000.0, 1),
            "anomaly": round(snap.anomaly_score, 4),
            "oee": oee_dict.get("oee", 0.0),
            "pdm_warning": pdm_warning,
        }
        active_codes = self._active_alarm_codes(snap, pdm_warning)
        with self._state_lock:
            self._history.append(point)
            self._acked_alarm_codes.intersection_update(active_codes)

    def submit_operator_command(
        self,
        command: StationCommand,
        *,
        belt_speed_sp_mps: float | None = None,
    ) -> bool:
        if command in (StationCommand.HOME_COMPLETE, StationCommand.TRIGGER_FAULT):
            return False
        if belt_speed_sp_mps is not None and not math.isfinite(belt_speed_sp_mps):
            return False
        try:
            self._plc.bus.submit_command(
                ControlCommand(
                    command=command,
                    source="scada_hmi",
                    belt_speed_sp_mps=belt_speed_sp_mps,
                )
            )
        except queue.Full:
            return False
        return True

    def apply_jog_heartbeat(
        self,
        *,
        active: bool,
        belt_speed_mps: float | None = None,
        pusher_extend: bool | None = None,
        arm_rad: list[float] | None = None,
        gripper_m: float | None = None,
    ) -> bool:
        if self._plc.state != LineState.MANUAL_JOG:
            return False
        with self._state_lock:
            if not self._was_manual_jog:
                self._was_manual_jog = True
                self._saved_auto_speed_mps = self._plc.belt_speed_setpoint_mps
            if active:
                self._jog_deadman_active = True
                self._jog_deadman_deadline = time.monotonic() + _JOG_DEADMAN_TIMEOUT_S
            else:
                self._jog_deadman_active = False

        if not active:
            self._plc.set_conveyor_enable(False)
            self._plc.set_pusher_override(False)
            return True

        if belt_speed_mps is not None and math.isfinite(belt_speed_mps):
            self._plc.set_belt_speed_setpoint(belt_speed_mps)
            self._plc.set_conveyor_enable(belt_speed_mps > 0.0)
        if pusher_extend is not None:
            self._plc.set_pusher_override(pusher_extend)
        if arm_rad is not None and len(arm_rad) == 6:
            self._plc.set_jog_targets(arm_rad=tuple(arm_rad), gripper_m=gripper_m)
        elif gripper_m is not None:
            self._plc.set_jog_targets(gripper_m=gripper_m)
        return True

    def ack_alarms(self) -> None:
        snap = self._plc.bus.latest_snapshot()
        active_codes = self._active_alarm_codes(snap, self._edge.last_pdm.predictive_warning)
        with self._state_lock:
            self._acked_alarm_codes.update(active_codes)

    def inject_fault(self, action: str) -> bool:
        if action == "jam":
            self._plc.inject_physical_jam(True)
            return True
        if action == "clear_jam":
            self._plc.inject_physical_jam(False)
            return True
        if action == "thermal_spike":
            self._plc.set_thermal_load(4.0)
            return True
        if action == "thermal_normal":
            self._plc.set_thermal_load(1.0)
            return True
        if action == "mqtt_cut":
            self._edge.set_link_cut(True)
            return True
        if action == "mqtt_restore":
            self._edge.set_link_cut(False)
            return True
        if action == "spawn_defect":
            with self._plant.locked_model_data() as (model, data):
                spawn_z = self._wcfg.conveyor_top_z + self._wcfg.workpiece_half_size[2] + 0.001
                data.joint(workpiece_joint_name(0)).qpos[:3] = [
                    self._wcfg.conveyor_x,
                    self._wcfg.conveyor_aoi_y,
                    spawn_z,
                ]
                data.joint(workpiece_joint_name(0)).qvel[:] = 0.0
                apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.REJECT_SCRATCH)
            with self._state_lock:
                self._aoi_cache = (0.0, b"")
            return True
        if action == "clear_all":
            self._plc.inject_physical_jam(False)
            self._plc.set_thermal_load(1.0)
            self._edge.set_link_cut(False)
            with self._plant.locked_model_data() as (model, data):
                apply_workpiece_defect_appearance(model, data, 0, InspectionVerdict.PASS)
            with self._state_lock:
                self._aoi_cache = (0.0, b"")
            return True
        return False

    async def render_aoi_png_async(self) -> bytes:
        if self._executors_shutdown:
            return b""
        now = time.monotonic()
        with self._state_lock:
            cached_ts, cached_png = self._aoi_cache
        if cached_png and (now - cached_ts) < _CAMERA_CACHE_TTL_S:
            return cached_png
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._render_executor, self.render_aoi_png)

    async def render_overview_png_async(self) -> bytes:
        if self._executors_shutdown:
            return b""
        now = time.monotonic()
        with self._state_lock:
            cached_ts, cached_png = self._overview_cache
        if cached_png and (now - cached_ts) < _CAMERA_CACHE_TTL_S:
            return cached_png
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._render_executor, self.render_overview_png)

    def render_aoi_png(self) -> bytes:
        with self._render_lock:
            with self._plant.locked_model_data() as (model, data):
                det, rgb = self._aoi.inspect_live(model, data, expect_motion=False)
            annotated = self._aoi.annotate_frame(rgb, det)
            bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", bgr)
            png = bytes(buf.tobytes()) if ok else b""
            with self._state_lock:
                self._last_aoi = det
                if png:
                    self._aoi_cache = (time.monotonic(), png)
            return png

    def render_overview_png(self) -> bytes:
        with self._render_lock:
            with self._plant.locked_model_data() as (model, data):
                renderer = self._overview_renderer
                if renderer is None:
                    off_w = int(model.vis.global_.offwidth)
                    off_h = int(model.vis.global_.offheight)
                    w = min(_OVERVIEW_CAMERA_WIDTH, off_w) if off_w > 0 else _OVERVIEW_CAMERA_WIDTH
                    h = (
                        min(_OVERVIEW_CAMERA_HEIGHT, off_h)
                        if off_h > 0
                        else _OVERVIEW_CAMERA_HEIGHT
                    )
                    renderer = mujoco.Renderer(model, height=h, width=w)
                    self._overview_renderer = renderer
                renderer.update_scene(
                    data, camera=self._overview_cam, scene_option=self._overview_opt
                )
                rgb = np.asarray(renderer.render(), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", bgr)
            png = bytes(buf.tobytes()) if ok else b""
            if png:
                with self._state_lock:
                    self._overview_cache = (time.monotonic(), png)
            return png

    def snapshot_dict(self) -> dict[str, Any]:
        snap = self._plc.bus.latest_snapshot()
        s = snap.sensors
        oee = self._edge.last_oee
        pdm = self._edge.last_pdm
        with self._state_lock:
            aoi = self._last_aoi
            acked_codes = set(self._acked_alarm_codes)
            jog_active = self._jog_deadman_active

        try:
            buffered = self._edge.buffer.count()
        except RuntimeError:
            buffered = 0

        alarms: list[dict[str, Any]] = []
        if snap.state == LineState.E_STOP:
            alarms.append(
                {
                    "priority": "P1",
                    "code": "E_STOP_ACTIVE",
                    "message": "Emergency Stop latched — physical STO active",
                    "acked": "E_STOP_ACTIVE" in acked_codes,
                }
            )
        elif snap.fault != FaultCode.NONE:
            alarms.append(
                {
                    "priority": "P1",
                    "code": snap.fault.value,
                    "message": f"Physical plant fault: {snap.fault.value}",
                    "acked": snap.fault.value in acked_codes,
                }
            )
        if pdm.predictive_warning:
            alarms.append(
                {
                    "priority": "P2",
                    "code": "PREDICTIVE_WARNING",
                    "message": f"IsolationForest motor anomaly (score {pdm.score:.3f})",
                    "acked": "PREDICTIVE_WARNING" in acked_codes,
                }
            )

        return {
            "seq": snap.seq,
            "timestamp": snap.timestamp.isoformat(),
            "sim_time_s": round(s.sim_time_s, 3),
            "state": snap.state.value,
            "fault": snap.fault.value,
            "safety": {
                "chain_ok": snap.safety.chain_ok,
                "estop_pressed": snap.safety.estop_button_pressed,
                "guard_closed": snap.safety.guard_closed,
                "light_curtain_clear": snap.safety.light_curtain_clear,
                "torque_enabled": snap.actuators.torque_enable,
                "brakes_engaged": snap.actuators.engage_brakes,
            },
            "conveyor": {
                "speed_setpoint_mmps": round(self._plc.belt_speed_setpoint_mps * 1000.0, 1),
                "belt_speed_mmps": round(s.belt_speed_mps * 1000.0, 1),
                "enabled": self._plc.conveyor_enabled,
                "motor_torque_nm": round(s.motor_torque_nm, 3),
                "motor_current_a": round(s.motor_current_a, 3),
                "motor_temp_c": round(s.motor_temp_c, 2),
                "motor_vibration_mms": round(s.motor_vibration_mms, 3),
                "pusher_pos_mm": round(s.pusher_pos_m * 1000.0, 1),
                "jam_injected": self._plc.jam_injected,
                "thermal_load_multiplier": self._plc.thermal_load_multiplier,
                "photoeyes": {
                    "infeed": s.pe_infeed,
                    "aoi": s.pe_aoi,
                    "reject": s.pe_reject,
                    "pick": s.pe_pick,
                },
            },
            "robot": {
                "arm_qpos_rad": [round(v, 4) for v in s.arm_qpos_rad[:6]],
                "arm_torque_nm": [round(v, 2) for v in s.arm_torque_nm[:6]],
                "gripper_pos_mm": round(s.gripper_qpos_m[0] * 1000.0, 2),
                "finger_force_n": [round(v, 2) for v in s.touch_finger_n],
                "jog_deadman_active": jog_active,
            },
            "aoi": {
                "found": aoi.found,
                "verdict": aoi.verdict.value,
                "confidence": round(aoi.confidence, 3),
                "yaw_deg": round(aoi.yaw_deg, 2),
                "world_xy_mm": (
                    [round(aoi.world_xy[0] * 1000.0, 1), round(aoi.world_xy[1] * 1000.0, 1)]
                    if aoi.world_xy is not None
                    else None
                ),
                "camera_frozen": aoi.camera_frozen,
                "reason": aoi.reason,
            },
            "oee": oee.model_dump(),
            "pdm": {
                "ready": pdm.ready,
                "score": pdm.score,
                "is_anomalous": pdm.is_anomalous_window,
                "predictive_warning": pdm.predictive_warning,
                "consecutive": pdm.consecutive_anomalies,
            },
            "ot": {
                "modbus_port": self._modbus_bound_port,
                "opcua_endpoint": self._opcua_endpoint,
                "studio_port": self._cfg.studio_port,
                "studio_url": f"http://localhost:{self._cfg.studio_port}",
                "mqtt_connected": self._edge.mqtt_connected,
                "mqtt_buffered_rows": buffered,
                "mqtt_published_count": self._edge.published_count,
            },
            "alarms": alarms,
        }

    def history_list(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return list(self._history)
