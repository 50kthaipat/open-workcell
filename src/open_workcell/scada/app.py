from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from open_workcell.core.models import StationCommand
from open_workcell.scada.runtime import StackConfig, WorkcellStack

_STATIC_DIR = Path(__file__).parent / "static"


class CommandRequest(BaseModel):
    command: StationCommand
    belt_speed_sp_mps: float | None = Field(default=None, ge=0.0, le=0.60)


class JogHeartbeatRequest(BaseModel):
    active: bool = False
    belt_speed_mps: float | None = Field(default=None, ge=0.0, le=0.25)
    pusher_extend: bool | None = None
    arm_rad: list[float] | None = Field(default=None, min_length=6, max_length=6)
    gripper_m: float | None = Field(default=None, ge=0.005, le=0.038)


class SetpointRequest(BaseModel):
    belt_speed_sp_mps: float = Field(ge=0.0, le=0.60)


class FaultInjectRequest(BaseModel):
    action: Literal[
        "jam",
        "clear_jam",
        "thermal_spike",
        "thermal_normal",
        "mqtt_cut",
        "mqtt_restore",
        "spawn_defect",
        "clear_all",
    ]


def create_scada_app(
    stack: WorkcellStack | None = None,
    config: StackConfig | None = None,
    *,
    ws_interval_s: float = 0.10,
) -> FastAPI:
    """Create the FastAPI SCADA REST/WebSocket/Camera backend and ISA-101 Web HMI."""
    runtime = stack or WorkcellStack(config)
    owns_runtime = stack is None

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if owns_runtime:
            await runtime.start()
        try:
            yield
        finally:
            if owns_runtime:
                await runtime.stop()

    app = FastAPI(
        title="open-workcell v2 SCADA & OT Console",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.workcell_stack = runtime

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        snap = runtime.plc.bus.latest_snapshot()
        return {
            "status": "ok",
            "state": snap.state.value,
            "fault": snap.fault.value,
            "sim_time_s": round(snap.sensors.sim_time_s, 3),
        }

    @app.get("/api/v1/snapshot")
    async def get_snapshot() -> dict[str, Any]:
        return runtime.snapshot_dict()

    @app.get("/api/v1/history")
    async def get_history() -> dict[str, Any]:
        return {"points": runtime.history_list()}

    @app.post("/api/v1/command")
    async def post_command(req: CommandRequest) -> dict[str, Any]:
        ok = runtime.submit_operator_command(
            req.command,
            belt_speed_sp_mps=req.belt_speed_sp_mps,
        )
        if not ok:
            raise HTTPException(status_code=400, detail=f"Command rejected: {req.command.value}")
        return {"accepted": True, "command": req.command.value}

    @app.post("/api/v1/setpoint")
    async def post_setpoint(req: SetpointRequest) -> dict[str, Any]:
        runtime.plc.set_belt_speed_setpoint(req.belt_speed_sp_mps)
        return {
            "accepted": True,
            "belt_speed_sp_mps": runtime.plc.belt_speed_setpoint_mps,
        }

    @app.post("/api/v1/jog/heartbeat")
    async def post_jog_heartbeat(req: JogHeartbeatRequest) -> dict[str, Any]:
        ok = runtime.apply_jog_heartbeat(
            active=req.active,
            belt_speed_mps=req.belt_speed_mps,
            pusher_extend=req.pusher_extend,
            arm_rad=req.arm_rad,
            gripper_m=req.gripper_m,
        )
        if not ok:
            raise HTTPException(
                status_code=409,
                detail="Manual jog heartbeat only permitted in MANUAL_JOG state",
            )
        return {"accepted": True, "active": req.active}

    @app.post("/api/v1/alarms/ack")
    async def post_alarm_ack() -> dict[str, Any]:
        runtime.ack_alarms()
        return {"acknowledged": True}

    @app.post("/api/v1/fault/inject")
    async def post_fault_inject(req: FaultInjectRequest) -> dict[str, Any]:
        ok = runtime.inject_fault(req.action)
        if not ok:
            raise HTTPException(status_code=400, detail=f"Unsupported action: {req.action}")
        return {"accepted": True, "action": req.action}

    @app.get("/api/v1/camera/aoi.png")
    async def get_camera_aoi() -> Response:
        png = await runtime.render_aoi_png_async()
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/v1/camera/overview.png")
    async def get_camera_overview() -> Response:
        png = await runtime.render_overview_png_async()
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(runtime.snapshot_dict())
                await asyncio.sleep(ws_interval_s)
        except (WebSocketDisconnect, asyncio.CancelledError):
            return

    return app
