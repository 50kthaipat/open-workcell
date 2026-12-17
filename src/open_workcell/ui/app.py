from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from open_workcell.core.models import (
    FaultCode,
    InspectionVerdict,
    LineState,
    LineTelemetry,
    StationCommand,
)
from open_workcell.core.state_machine import InvalidTransitionError
from open_workcell.iiot import (
    EdgeGateway,
    MotorAnomalyDetector,
    OeeCalculator,
    PahoMqttTransport,
    SqliteTelemetryBuffer,
    TelemetryTransport,
)
from open_workcell.plc.line_sim import ConveyorLineSimulator
from open_workcell.robotics import (
    PickAndPlaceController,
    WorkcellConfig,
    compile_workcell,
    reset_workcell_to_home,
)
from open_workcell.vision import WorkcellVisionBridge, capture_overhead_frame


class ToggleableTransport:
    """Wrapper transport supporting live MQTT or simulated network-drop testing."""

    def __init__(self, inner: TelemetryTransport | None = None) -> None:
        self._inner = inner
        self.online = True
        self.published_count = 0

    def connect(self) -> None:
        if not self.online:
            raise ConnectionError("Broker offline (simulated outage)")
        if self._inner is not None:
            self._inner.connect()

    def disconnect(self) -> None:
        if self._inner is not None:
            self._inner.disconnect()

    def publish(self, topic: str, payload: str, qos: int = 1) -> None:
        if not self.online:
            raise ConnectionError("Broker offline (simulated outage)")
        if self._inner is not None:
            self._inner.publish(topic, payload, qos=qos)
        self.published_count += 1


class CommandRequest(BaseModel):
    command: StationCommand


class FaultRequest(BaseModel):
    fault: FaultCode


class NetworkRequest(BaseModel):
    online: bool


class CycleRequest(BaseModel):
    defect: InspectionVerdict | None = None


def _build_nominal_baseline() -> list[tuple[float, float, float]]:
    rng = np.random.default_rng(42)
    return [
        (
            float(43.5 + rng.normal(0.0, 0.9)),
            float(0.75 + rng.normal(0.0, 0.09)),
            float(2.15 + rng.normal(0.0, 0.14)),
        )
        for _ in range(120)
    ]


class WorkcellRuntime:
    """Stateful workcell runtime coordinating MuJoCo, AOI vision, PLC, IIoT, and OEE."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        mqtt_host: str | None = None,
        mqtt_port: int = 1883,
    ) -> None:
        self._lock = threading.Lock()
        self.cfg = WorkcellConfig()
        self.model, self.data = compile_workcell(self.cfg)
        self.sim = ConveyorLineSimulator(initial_state=LineState.AUTO_RUN)
        self.controller = PickAndPlaceController(self.model, self.cfg)
        self.bridge = WorkcellVisionBridge(
            self.model,
            self.sim,
            controller=self.controller,
            config=self.cfg,
        )

        inner_mqtt = (
            PahoMqttTransport(host=mqtt_host, port=mqtt_port, client_id="open-workcell-scada")
            if mqtt_host
            else None
        )
        self.transport = ToggleableTransport(inner_mqtt)
        if inner_mqtt is not None:
            try:
                self.transport.connect()
            except OSError:
                self.transport.online = False

        self.buffer = SqliteTelemetryBuffer(db_path)
        self.gateway = EdgeGateway(self.transport, self.buffer)
        self.oee_calc = OeeCalculator(
            scrap_cost_per_part_thb=45.0,
            downtime_cost_per_hour_thb=2400.0,
        )
        self.anomaly_detector = MotorAnomalyDetector(contamination=0.05, random_state=42).fit(
            _build_nominal_baseline()
        )

        self._started_at = time.monotonic()
        self._downtime_s = 0.0
        self._last_step_at = self._started_at
        self._part_seq = 0
        self._last_annotated_rgb = capture_overhead_frame(self.model, self.data)
        self._last_verdict = InspectionVerdict.PENDING

    def _advance_clock_locked(self) -> LineTelemetry:
        now = time.monotonic()
        dt = max(0.01, min(1.0, now - self._last_step_at))
        self._last_step_at = now
        if self.sim.state != LineState.AUTO_RUN:
            self._downtime_s += dt
        return self.sim.step(dt)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            telemetry = self._advance_clock_locked()
            self.gateway.publish(telemetry)
            planned_s = max(1.0, time.monotonic() - self._started_at)
            oee = self.oee_calc.calculate(
                planned_production_time_s=planned_s,
                downtime_s=self._downtime_s,
                ideal_cycle_time_s=4.5,
                good_parts=telemetry.good_parts,
                rejected_parts=telemetry.rejected_parts,
            )
            anomaly = self.anomaly_detector.predict(telemetry)
            return {
                "telemetry": telemetry.model_dump(mode="json"),
                "oee": oee.model_dump(mode="json"),
                "anomaly": {
                    "is_anomaly": anomaly.is_anomaly,
                    "score": round(anomaly.score, 4),
                },
                "edge": {
                    "online": self.transport.online,
                    "pending_buffer_count": self.buffer.pending_count(),
                    "published_count": self.transport.published_count,
                },
                "last_verdict": self._last_verdict.value,
            }

    def apply_command(self, command: StationCommand) -> dict[str, Any]:
        with self._lock:
            try:
                self.sim.apply_command(command)
            except InvalidTransitionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            if command == StationCommand.RESET:
                reset_workcell_to_home(self.model, self.data, self.cfg)
        return self.get_status()

    def inject_fault(self, fault: FaultCode) -> dict[str, Any]:
        with self._lock:
            if fault == FaultCode.NONE:
                raise HTTPException(status_code=400, detail="fault must not be NONE")
            try:
                self.sim.inject_fault(fault)
                self.sim.step(1.0)
            except InvalidTransitionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return self.get_status()

    def set_network_online(self, online: bool) -> dict[str, Any]:
        with self._lock:
            self.transport.online = online
            flushed = 0
            if online:
                try:
                    self.transport.connect()
                except OSError:
                    self.transport.online = False
                else:
                    flushed = self.gateway.flush()
        status = self.get_status()
        status["edge"]["flushed_on_toggle"] = flushed
        return status

    def run_cycle(self, defect: InspectionVerdict | None = None) -> dict[str, Any]:
        with self._lock:
            if self.sim.state != LineState.AUTO_RUN:
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot run inspection cycle while line is {self.sim.state.value}",
                )
            reset_workcell_to_home(self.model, self.data, self.cfg)
            for _ in range(50):
                mujoco.mj_step(self.model, self.data)
            self._part_seq += 1
            result, phase = self.bridge.inspect_and_sort(
                self.data,
                workpiece_id=f"wp-{self._part_seq:04d}",
                injected_defect=defect,
                settle_steps=200,
            )
            self._last_annotated_rgb = result.annotated_rgb
            self._last_verdict = result.workpiece.verdict
        status = self.get_status()
        status["cycle"] = {
            "workpiece": result.workpiece.model_dump(mode="json"),
            "final_phase": phase.value,
        }
        return status

    def latest_camera_png(self) -> bytes:
        with self._lock:
            bgr = cv2.cvtColor(self._last_annotated_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode camera frame")
        return buf.tobytes()

    def close(self) -> None:
        self.buffer.close()


_DASHBOARD_HTML = Path(__file__).with_name("index.html").read_text(encoding="utf-8")


def create_app(runtime: WorkcellRuntime | None = None) -> FastAPI:
    db_path = os.environ.get("WORKCELL_DB_PATH", ":memory:")
    mqtt_host = os.environ.get("MQTT_HOST")
    mqtt_port = int(os.environ.get("MQTT_PORT", "1883"))
    rt = runtime or WorkcellRuntime(db_path=db_path, mqtt_host=mqtt_host, mqtt_port=mqtt_port)

    app = FastAPI(title="open-workcell SCADA API", version="0.1.0")
    app.state.runtime = rt

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _DASHBOARD_HTML

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return rt.get_status()

    @app.post("/api/command")
    def post_command(req: CommandRequest) -> dict[str, Any]:
        return rt.apply_command(req.command)

    @app.post("/api/fault")
    def post_fault(req: FaultRequest) -> dict[str, Any]:
        return rt.inject_fault(req.fault)

    @app.post("/api/network")
    def post_network(req: NetworkRequest) -> dict[str, Any]:
        return rt.set_network_online(req.online)

    @app.post("/api/cycle")
    def post_cycle(req: CycleRequest | None = None) -> dict[str, Any]:
        defect = req.defect if req is not None else None
        return rt.run_cycle(defect=defect)

    @app.get("/api/camera/latest.png")
    def get_camera_png() -> Response:
        return Response(content=rt.latest_camera_png(), media_type="image/png")

    return app


app = create_app()
