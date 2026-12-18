from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class MotorPhysicsConfig:
    """Electro-thermal and ISO 10816 vibration parameters for the conveyor drive motor."""

    gear_efficiency: float = 0.88
    no_load_current_a: float = 0.35
    torque_constant_nm_per_a: float = 1.65
    winding_resistance_ohm: float = 1.8
    core_loss_w_per_rads: float = 0.25
    thermal_resistance_k_per_w: float = 2.6
    thermal_capacitance_j_per_k: float = 140.0
    ambient_temp_c: float = 26.0
    thermal_scale: float = 1.0
    vib_window_samples: int = 150
    hp_cutoff_hz: float = 2.0


@dataclass(frozen=True, slots=True)
class MotorTelemetry:
    torque_nm: float
    current_a: float
    temp_c: float
    vibration_mms: float


class MotorPhysicsModel:
    """Derives motor current, RC thermal temperature, and ISO 10816 RMS vibration from MuJoCo."""

    def __init__(self, config: MotorPhysicsConfig | None = None) -> None:
        self._cfg = config or MotorPhysicsConfig()
        self._temp_c = self._cfg.ambient_temp_c
        self._gravity_est: NDArray[np.float64] | None = None
        self._vel_est = np.zeros(3, dtype=np.float64)
        self._vel_sq_window: deque[float] = deque(maxlen=self._cfg.vib_window_samples)

    @property
    def temp_c(self) -> float:
        return self._temp_c

    def reset(self) -> None:
        self._temp_c = self._cfg.ambient_temp_c
        self._gravity_est = None
        self._vel_est[:] = 0.0
        self._vel_sq_window.clear()

    def update(
        self,
        *,
        actuator_torque_nm: float,
        shaft_omega_rads: float,
        accel_mps2: NDArray[np.float64],
        energized: bool,
        dt_s: float,
        thermal_load_multiplier: float = 1.0,
    ) -> MotorTelemetry:
        cfg = self._cfg
        torque_m = abs(actuator_torque_nm) / cfg.gear_efficiency
        current_a = (
            cfg.no_load_current_a + torque_m / cfg.torque_constant_nm_per_a if energized else 0.0
        )

        if dt_s <= 0.0:
            return MotorTelemetry(
                torque_nm=torque_m,
                current_a=current_a,
                temp_c=self._temp_c,
                vibration_mms=0.0,
            )

        # Lumped RC winding thermal integration.
        p_copper = (current_a**2) * cfg.winding_resistance_ohm * thermal_load_multiplier
        p_core = cfg.core_loss_w_per_rads * abs(shaft_omega_rads)
        p_diss = (self._temp_c - cfg.ambient_temp_c) / cfg.thermal_resistance_k_per_w
        dt_th = dt_s * cfg.thermal_scale
        self._temp_c = max(
            cfg.ambient_temp_c,
            self._temp_c + (dt_th / cfg.thermal_capacitance_j_per_k) * (p_copper + p_core - p_diss),
        )

        # Exact discrete exponential HPF (2 Hz < 4-6 Hz shaft fundamental) to ISO 10816 mm/s RMS.
        acc = np.asarray(accel_mps2, dtype=np.float64).reshape(3)
        if self._gravity_est is None:
            self._gravity_est = acc.copy()
            return MotorTelemetry(
                torque_nm=torque_m,
                current_a=current_a,
                temp_c=self._temp_c,
                vibration_mms=0.0,
            )

        alpha_hp = 1.0 - math.exp(-2.0 * math.pi * cfg.hp_cutoff_hz * dt_s)
        self._gravity_est += alpha_hp * (acc - self._gravity_est)
        acc_ac = acc - self._gravity_est
        self._vel_est = (1.0 - alpha_hp) * self._vel_est + acc_ac * dt_s
        self._vel_sq_window.append(float(np.dot(self._vel_est, self._vel_est)))

        mean_sq = sum(self._vel_sq_window) / max(1, len(self._vel_sq_window))
        vib_mms = 1000.0 * math.sqrt(mean_sq)

        return MotorTelemetry(
            torque_nm=torque_m,
            current_a=current_a,
            temp_c=self._temp_c,
            vibration_mms=vib_mms,
        )
