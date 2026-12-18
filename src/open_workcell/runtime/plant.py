from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Generator

import mujoco
import numpy as np

from open_workcell.core.bus import WorkcellBus
from open_workcell.core.models import (
    ActuatorCommandFrame,
    PlantSensorFrame,
)
from open_workcell.robotics.spec import (
    ARM_JOINT_NAMES,
    CONVEYOR_DRIVE_ACTUATOR,
    CONVEYOR_DRIVE_JOINT,
    EE_SITE_NAME,
    GRIPPER_JOINT_NAMES,
    JAM_SHOE_ACTUATOR,
    REJECT_PUSHER_ACTUATOR,
    REJECT_PUSHER_JOINT,
    WorkcellConfig,
    compile_workcell,
    is_photoeye_triggered,
    reset_workcell_to_home,
)
from open_workcell.runtime.motor_physics import MotorPhysicsConfig, MotorPhysicsModel


class SafetyGate:
    """Applies ActuatorCommandFrame to MuJoCo with physical STO (forcerange=0) and brakes."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._nominal_forcerange = np.asarray(model.actuator_forcerange, dtype=np.float64).copy()
        self._nominal_damping = np.asarray(model.dof_damping, dtype=np.float64).copy()
        self._arm_dofs = [int(model.joint(n).dofadr[0]) for n in ARM_JOINT_NAMES]
        self._drive_dof = int(model.joint(CONVEYOR_DRIVE_JOINT).dofadr[0])
        self._sto_act_ids = [
            int(model.actuator(CONVEYOR_DRIVE_ACTUATOR).id),
            int(model.actuator(REJECT_PUSHER_ACTUATOR).id),
            *(int(model.actuator(n).id) for n in ARM_JOINT_NAMES),
        ]
        self._torque_enabled = True
        self._brakes_engaged = False

    @property
    def torque_enabled(self) -> bool:
        return self._torque_enabled

    @property
    def brakes_engaged(self) -> bool:
        return self._brakes_engaged

    def reset(self) -> None:
        """Restore nominal actuator limits and joint damping on plant reset."""
        self._model.actuator_forcerange[:] = self._nominal_forcerange
        self._model.dof_damping[:] = self._nominal_damping
        self._torque_enabled = True
        self._brakes_engaged = False

    def _set_brakes(self, engage: bool) -> None:
        if engage == self._brakes_engaged:
            return
        if engage:
            for dof in self._arm_dofs:
                self._model.dof_damping[dof] = self._nominal_damping[dof] * 40.0
            self._model.dof_damping[self._drive_dof] = self._nominal_damping[self._drive_dof] * 25.0
        else:
            self._model.dof_damping[:] = self._nominal_damping
        self._brakes_engaged = engage

    def _apply_sto(
        self,
        data: mujoco.MjData,
        engage_brakes: bool,
        jam_shoe_target_m: float,
    ) -> None:
        if self._torque_enabled:
            for act_id in self._sto_act_ids:
                self._model.actuator_forcerange[act_id] = [0.0, 0.0]
            # Latch current gripper ctrl once on STO entry to preserve clamping force without drift.
            for f_name in GRIPPER_JOINT_NAMES:
                data.actuator(f_name).ctrl[0] = float(data.actuator(f_name).ctrl[0])
            self._torque_enabled = False
        self._set_brakes(engage_brakes)
        data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 0.0
        data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.0
        data.actuator(JAM_SHOE_ACTUATOR).ctrl[0] = jam_shoe_target_m

    def _reenergize_bumpless(self, data: mujoco.MjData, jam_shoe_target_m: float) -> None:
        self._model.actuator_forcerange[:] = self._nominal_forcerange
        self._set_brakes(False)
        for name in ARM_JOINT_NAMES:
            data.actuator(name).ctrl[0] = float(data.joint(name).qpos[0])
        data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 0.0
        data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = float(
            data.joint(REJECT_PUSHER_JOINT).qpos[0]
        )
        data.actuator(JAM_SHOE_ACTUATOR).ctrl[0] = jam_shoe_target_m
        self._torque_enabled = True

    def apply(
        self,
        data: mujoco.MjData,
        cmd: ActuatorCommandFrame,
        *,
        jam_shoe_target_m: float = 0.0,
    ) -> None:
        if not cmd.torque_enable:
            self._apply_sto(data, cmd.engage_brakes, jam_shoe_target_m)
            return

        if not self._torque_enabled:
            # First tick after STO latches live qpos to prevent step-torque impulses.
            self._reenergize_bumpless(data, jam_shoe_target_m)
            return

        self._set_brakes(cmd.engage_brakes)
        data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = cmd.conveyor_omega_rads
        data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = cmd.pusher_target_m
        data.actuator(JAM_SHOE_ACTUATOR).ctrl[0] = jam_shoe_target_m

        for name, val in zip(ARM_JOINT_NAMES, cmd.arm_target_rad, strict=True):
            data.actuator(name).ctrl[0] = val
        for name, val in zip(GRIPPER_JOINT_NAMES, cmd.gripper_target_m, strict=True):
            data.actuator(name).ctrl[0] = val


class PhysicsPlant:
    """Sole 500 Hz owner of MuJoCo MjModel/MjData, sensors, SafetyGate, and motor physics."""

    def __init__(
        self,
        bus: WorkcellBus | None = None,
        config: WorkcellConfig | None = None,
        motor_config: MotorPhysicsConfig | None = None,
    ) -> None:
        self.cfg = config or WorkcellConfig()
        self.bus = bus or WorkcellBus()
        self.model, self.data = compile_workcell(self.cfg)
        self.safety_gate = SafetyGate(self.model)
        self.motor = MotorPhysicsModel(motor_config)

        self._lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._jam_shoe_target_m = 0.0
        self._thermal_load_multiplier = 1.0
        self._thread: threading.Thread | None = None
        self._step_count = 0

    @property
    def step_count(self) -> int:
        with self._lock:
            return self._step_count

    @contextlib.contextmanager
    def locked_model_data(self) -> Generator[tuple[mujoco.MjModel, mujoco.MjData], None, None]:
        """Yield (model, data) while holding the physics plant lock for safe rendering/reset."""
        with self._lock:
            yield self.model, self.data

    def bind_external_model(self, model: mujoco.MjModel, data: mujoco.MjData) -> PlantSensorFrame:
        """Bind to an externally owned (model, data) pair such as MuJoCo Studio's live scene."""
        with self._lock:
            self.model = model
            self.data = data
            self.safety_gate = SafetyGate(self.model)
            reset_workcell_to_home(self.model, self.data, self.cfg)
            self.motor.reset()
            self._step_count = 0
            frame = self._read_sensors_locked(energized=False, dt_s=0.0)
            self.bus.publish_sensors(frame)
            return frame

    def reset(self) -> PlantSensorFrame:
        with self._lock:
            self.safety_gate.reset()
            reset_workcell_to_home(self.model, self.data, self.cfg)
            self.motor.reset()
            self._jam_shoe_target_m = 0.0
            self._thermal_load_multiplier = 1.0
            self._step_count = 0
            frame = self._read_sensors_locked(energized=False, dt_s=0.0)
            self.bus.publish_sensors(frame)
            return frame

    def set_physical_jam(self, active: bool) -> None:
        with self._lock:
            self._jam_shoe_target_m = 0.016 if active else 0.0

    def set_thermal_load_multiplier(self, multiplier: float) -> None:
        with self._lock:
            self._thermal_load_multiplier = max(1.0, float(multiplier))

    def prepare_step(self, cmd: ActuatorCommandFrame | None = None) -> None:
        """Apply SafetyGate controls prior to an externally driven mj_step (e.g., Studio)."""
        active_cmd = cmd or self.bus.latest_actuators()
        with self._lock:
            self.safety_gate.apply(
                self.data,
                active_cmd,
                jam_shoe_target_m=self._jam_shoe_target_m,
            )

    def observe_post_step(self, cmd: ActuatorCommandFrame | None = None) -> PlantSensorFrame:
        """Read sensors after an externally driven mj_step and publish atomically to bus."""
        active_cmd = cmd or self.bus.latest_actuators()
        with self._lock:
            self._step_count += 1
            frame = self._read_sensors_locked(
                energized=active_cmd.torque_enable and self.safety_gate.torque_enabled,
                dt_s=self.cfg.timestep,
            )
            self.bus.publish_sensors(frame)
            return frame

    def step_once(self, cmd: ActuatorCommandFrame | None = None) -> PlantSensorFrame:
        """Advance physics by one 2 ms step with SafetyGate enforcement and publish sensors."""
        active_cmd = cmd or self.bus.latest_actuators()
        with self._lock:
            self.safety_gate.apply(
                self.data,
                active_cmd,
                jam_shoe_target_m=self._jam_shoe_target_m,
            )
            mujoco.mj_step(self.model, self.data)
            self._step_count += 1
            frame = self._read_sensors_locked(
                energized=active_cmd.torque_enable and self.safety_gate.torque_enabled,
                dt_s=self.cfg.timestep,
            )
            self.bus.publish_sensors(frame)
            return frame

    def step_n(self, steps: int, cmd: ActuatorCommandFrame | None = None) -> PlantSensorFrame:
        frame = self.bus.latest_sensors()
        for _ in range(steps):
            frame = self.step_once(cmd)
        return frame

    def atomic_state(self) -> tuple[PlantSensorFrame, bool]:
        """Return (latest_sensors, torque_enabled) consistently under the plant lock."""
        with self._lock:
            return self.bus.latest_sensors(), self.safety_gate.torque_enabled

    def _has_unexpected_arm_contact(self) -> bool:
        for idx in range(int(self.data.ncon)):
            c = self.data.contact[idx]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
            names = (g1, g2)
            has_arm = any(
                n.startswith(("shoulder_", "elbow_", "wrist_", "gripper_palm")) for n in names
            )
            has_struct = any(
                n.startswith(("conveyor_", "good_bin", "reject_bin", "floor", "pedestal"))
                for n in names
            )
            if has_arm and has_struct:
                return True
        return False

    def _read_sensors_locked(self, *, energized: bool, dt_s: float) -> PlantSensorFrame:
        d = self.data
        shaft_omega = float(d.sensor(f"jvel_{CONVEYOR_DRIVE_JOINT}").data[0])
        belt_speed = max(0.0, shaft_omega * self.cfg.roller_radius)
        raw_torque = float(d.sensor(f"afrc_{CONVEYOR_DRIVE_ACTUATOR}").data[0])
        accel = np.asarray(d.sensor("accel_motor_mount").data, dtype=np.float64).copy()

        m_tel = self.motor.update(
            actuator_torque_nm=raw_torque,
            shaft_omega_rads=shaft_omega,
            accel_mps2=accel,
            energized=energized,
            dt_s=dt_s,
            thermal_load_multiplier=self._thermal_load_multiplier,
        )

        ee_pos = np.asarray(d.site(EE_SITE_NAME).xpos, dtype=np.float64)
        return PlantSensorFrame(
            sim_time_s=float(d.time),
            belt_speed_mps=belt_speed,
            motor_torque_nm=m_tel.torque_nm,
            motor_current_a=m_tel.current_a,
            motor_temp_c=m_tel.temp_c,
            motor_vibration_mms=m_tel.vibration_mms,
            pusher_pos_m=float(d.sensor(f"jpos_{REJECT_PUSHER_JOINT}").data[0]),
            pe_infeed=is_photoeye_triggered(float(d.sensor("pe_infeed").data[0])),
            pe_aoi=is_photoeye_triggered(float(d.sensor("pe_aoi").data[0])),
            pe_reject=is_photoeye_triggered(float(d.sensor("pe_reject").data[0])),
            pe_pick=is_photoeye_triggered(float(d.sensor("pe_pick").data[0])),
            touch_finger_n=(
                float(d.sensor("touch_finger_left").data[0]),
                float(d.sensor("touch_finger_right").data[0]),
            ),
            touch_good_bin_n=float(d.sensor("touch_good_bin_floor").data[0]),
            touch_reject_bin_n=float(d.sensor("touch_reject_bin_floor").data[0]),
            touch_pusher_n=float(d.sensor("touch_pusher_face").data[0]),
            arm_qpos_rad=tuple(float(d.sensor(f"jpos_{n}").data[0]) for n in ARM_JOINT_NAMES),
            arm_qvel_rads=tuple(float(d.sensor(f"jvel_{n}").data[0]) for n in ARM_JOINT_NAMES),
            arm_torque_nm=tuple(float(d.sensor(f"afrc_{n}").data[0]) for n in ARM_JOINT_NAMES),
            gripper_qpos_m=(
                float(d.sensor("jpos_finger_left").data[0]),
                float(d.sensor("jpos_finger_right").data[0]),
            ),
            tcp_pose_m=(float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2]), 0.0, 0.0, 0.0),
            unexpected_arm_contact=self._has_unexpected_arm_contact(),
        )

    def start_background(self, *, rt_factor: float = 1.0) -> None:
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()

            def _loop() -> None:
                dt = self.cfg.timestep / max(0.05, rt_factor)
                next_tick = time.perf_counter()
                while not self._stop_event.is_set():
                    self.step_once()
                    next_tick += dt
                    sleep_s = next_tick - time.perf_counter()
                    if sleep_s > 0.0:
                        self._stop_event.wait(timeout=sleep_s)
                    else:
                        next_tick = time.perf_counter()

            self._thread = threading.Thread(target=_loop, name="PhysicsPlantThread", daemon=True)
            self._thread.start()

    def stop_background(self, timeout_s: float = 2.0) -> None:
        with self._thread_lock:
            self._stop_event.set()
            thread = self._thread
            if thread is not None:
                thread.join(timeout=timeout_s)
                if not thread.is_alive():
                    self._thread = None
