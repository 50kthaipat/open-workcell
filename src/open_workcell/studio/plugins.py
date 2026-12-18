from __future__ import annotations

from typing import Any

from mujoco.studio import messages, plugin

from open_workcell.core.bus import WorkcellBus
from open_workcell.core.models import ActuatorCommandFrame
from open_workcell.robotics.spec import WorkcellConfig, build_workcell_spec
from open_workcell.runtime.plant import PhysicsPlant
from open_workcell.studio.messages import (
    InjectFaultEvent,
    SetConveyorSpeedEvent,
    TriggerEstopEvent,
    WorkcellTelemetrySnapshot,
)


class WorkcellSimPlugin(plugin.SimPlugin):
    """Simulation-thread plugin binding Studio's live (model, data) directly to PhysicsPlant."""

    def __init__(
        self,
        bus: WorkcellBus | None = None,
        config: WorkcellConfig | None = None,
    ) -> None:
        self.cfg = config or WorkcellConfig()
        self.bus = bus or WorkcellBus()
        self.plant = PhysicsPlant(bus=self.bus, config=self.cfg)
        self._max_speed_mps = 36.36 * self.cfg.roller_radius
        self._speed_mps = 0.35
        self._estop_active = False
        self._jam_active = False

    def build_snapshot(self) -> WorkcellTelemetrySnapshot:
        sens, torque_ok = self.plant.atomic_state()
        return WorkcellTelemetrySnapshot(
            sim_time_s=sens.sim_time_s,
            belt_speed_mps=sens.belt_speed_mps,
            motor_current_a=sens.motor_current_a,
            motor_temp_c=sens.motor_temp_c,
            motor_vibration_mms=sens.motor_vibration_mms,
            pe_infeed=sens.pe_infeed,
            pe_aoi=sens.pe_aoi,
            pe_reject=sens.pe_reject,
            pe_pick=sens.pe_pick,
            torque_enabled=torque_ok,
        )

    def _current_command(self) -> ActuatorCommandFrame:
        omega = 0.0 if self._estop_active else self._speed_mps / self.cfg.roller_radius
        return ActuatorCommandFrame(
            torque_enable=not self._estop_active,
            engage_brakes=self._estop_active,
            conveyor_omega_rads=omega,
            arm_target_rad=self.cfg.home_qpos,
            gripper_target_m=(self.cfg.gripper_open_pos, self.cfg.gripper_open_pos),
        )

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        spec = build_workcell_spec(self.cfg)
        self.handle.set_model(spec)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        # Bind PhysicsPlant to Studio's authoritative compiled (model, data) and home it cleanly.
        self.plant.bind_external_model(event.model, event.data)
        self.bus.publish_actuators(self._current_command())

    @messages.handler
    def on_pre_step(self, _event: messages.PreStepEvent) -> None:
        self.plant.prepare_step()

    @messages.handler
    def on_post_step(self, _event: messages.PostStepEvent) -> None:
        self.plant.observe_post_step()
        if self._handle is not None and self.plant.step_count % 10 == 0:
            self.handle.send_to_viewer(self.build_snapshot())

    @messages.handler
    def on_hot_reload(self, _event: messages.HotReloadEvent) -> None:
        if self._handle is not None:
            self.handle.reload()

    @messages.handler
    def on_exit(self, _event: messages.ExitEvent) -> None:
        self.plant.stop_background()

    @messages.handler
    def on_set_speed(self, event: SetConveyorSpeedEvent) -> None:
        self._speed_mps = max(0.0, min(self._max_speed_mps, float(event.speed_mps)))
        self.bus.publish_actuators(self._current_command())

    @messages.handler
    def on_inject_fault(self, event: InjectFaultEvent) -> None:
        self._jam_active = bool(event.jam_active)
        self.plant.set_physical_jam(self._jam_active)

    @messages.handler
    def on_trigger_estop(self, event: TriggerEstopEvent) -> None:
        self._estop_active = bool(event.active)
        self.bus.publish_actuators(self._current_command())


class WorkcellViewerPlugin(plugin.ViewerPlugin):
    """Viewer-thread Dear ImGui plugin displaying live physical telemetry and fault triggers."""

    def __init__(self) -> None:
        self.latest: WorkcellTelemetrySnapshot | None = None
        self._speed_setpoint = 0.35
        self._jam_enabled = False
        self._estop_enabled = False

    @messages.handler
    def on_telemetry(self, snapshot: WorkcellTelemetrySnapshot) -> None:
        self.latest = snapshot

    @messages.handler
    def on_build_gui(self, _event: messages.BuildGuiEvent) -> None:
        self.submit_hosted_gui("Workcell OT Telemetry", self._draw_panel)

    def _draw_panel(self, imgui: Any) -> None:
        snap = self.latest
        if snap is None:
            imgui.text("Waiting for Workcell telemetry...")
            return
        imgui.text(f"Sim Time: {snap.sim_time_s:.2f} s")
        imgui.text(f"Belt Speed: {snap.belt_speed_mps:.3f} m/s")
        imgui.text(f"Motor: {snap.motor_current_a:.2f} A | {snap.motor_temp_c:.1f} C")
        imgui.text(f"Vib RMS: {snap.motor_vibration_mms:.2f} mm/s")
        changed, new_speed = imgui.slider_float("Belt SP (m/s)", self._speed_setpoint, 0.0, 0.60)
        if changed:
            self._speed_setpoint = float(new_speed)
            self.viewer.send_to_sim(SetConveyorSpeedEvent(speed_mps=self._speed_setpoint))
        jam_changed, jam_val = imgui.checkbox("Inject Physical Jam", self._jam_enabled)
        if jam_changed:
            self._jam_enabled = bool(jam_val)
            self.viewer.send_to_sim(InjectFaultEvent(jam_active=self._jam_enabled))
        estop_changed, estop_val = imgui.checkbox("E-STOP (STO)", self._estop_enabled)
        if estop_changed:
            self._estop_enabled = bool(estop_val)
            self.viewer.send_to_sim(TriggerEstopEvent(active=self._estop_enabled))
