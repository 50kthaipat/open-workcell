from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest

from open_workcell.core.models import PlantSensorFrame

# Physically meaningful per-channel minimum scale floors:
# [motor_temp_c (°C), motor_vibration_mms (mm/s), motor_current_a (A), torque_per_speed (Nm/(m/s))]
_MIN_CHANNEL_SCALE = np.array([3.0, 0.5, 0.35, 1.5], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class MotorAnomalyConfig:
    min_baseline_samples: int = 40
    consecutive_trigger: int = 5
    contamination: float = 0.02
    n_estimators: int = 64
    random_state: int = 42


@dataclass(frozen=True, slots=True)
class MotorAnomalyResult:
    ready: bool
    score: float
    is_anomalous_window: bool
    predictive_warning: bool
    consecutive_anomalies: int


def extract_motor_features(sensors: PlantSensorFrame) -> NDArray[np.float64] | None:
    """Build the 4D PdM feature vector from live MuJoCo motor/accelerometer telemetry."""
    raw = (
        float(sensors.motor_temp_c),
        float(sensors.motor_vibration_mms),
        float(sensors.motor_current_a),
        float(sensors.motor_torque_nm),
        float(sensors.belt_speed_mps),
    )
    if not all(math.isfinite(v) for v in raw):
        return None
    speed_denom = max(0.05, abs(raw[4]))
    torque_per_speed = abs(raw[3]) / speed_denom
    return np.array([raw[0], raw[1], raw[2], torque_per_speed], dtype=np.float64)


class MotorAnomalyDetector:
    """Online IsolationForest detector on live MuJoCo motor telemetry with hysteresis."""

    def __init__(self, config: MotorAnomalyConfig | None = None) -> None:
        self._cfg = config or MotorAnomalyConfig()
        self._min_samples = max(5, int(self._cfg.min_baseline_samples))
        self._trigger_count = max(1, int(self._cfg.consecutive_trigger))
        self._baseline: list[NDArray[np.float64]] = []
        self._model: IsolationForest | None = None
        self._mean: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
        self._scale: NDArray[np.float64] = np.ones(4, dtype=np.float64)
        self._consecutive = 0

    @property
    def ready(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        self._baseline.clear()
        self._model = None
        self._consecutive = 0

    def reset_hysteresis(self) -> MotorAnomalyResult:
        """Clear consecutive anomaly counter when the conveyor is intentionally stopped."""
        self._consecutive = 0
        return MotorAnomalyResult(
            ready=self._model is not None,
            score=0.0,
            is_anomalous_window=False,
            predictive_warning=False,
            consecutive_anomalies=0,
        )

    def fit_baseline(self, frames: list[PlantSensorFrame]) -> None:
        valid = [feat for f in frames if (feat := extract_motor_features(f)) is not None]
        if len(valid) < self._min_samples:
            raise ValueError(
                f"Need at least {self._min_samples} finite baseline frames, got {len(valid)}"
            )
        self._fit_matrix(np.vstack(valid))

    def _fit_matrix(self, matrix: NDArray[np.float64]) -> None:
        self._mean = np.mean(matrix, axis=0)
        std = np.std(matrix, axis=0)
        self._scale = np.maximum(std, _MIN_CHANNEL_SCALE)
        normed = (matrix - self._mean) / self._scale
        model = IsolationForest(
            n_estimators=self._cfg.n_estimators,
            contamination=cast(Any, self._cfg.contamination),
            random_state=self._cfg.random_state,
        )
        model.fit(normed)
        self._model = model
        self._baseline.clear()
        self._consecutive = 0

    def observe(
        self, sensors: PlantSensorFrame, *, collect_baseline: bool = True
    ) -> MotorAnomalyResult:
        feat = extract_motor_features(sensors)
        if feat is None:
            return MotorAnomalyResult(
                ready=self._model is not None,
                score=0.0,
                is_anomalous_window=False,
                predictive_warning=False,
                consecutive_anomalies=self._consecutive,
            )

        if self._model is None:
            if collect_baseline:
                self._baseline.append(feat)
                if len(self._baseline) >= self._min_samples:
                    self._fit_matrix(np.vstack(self._baseline))
            return MotorAnomalyResult(
                ready=self._model is not None,
                score=0.0,
                is_anomalous_window=False,
                predictive_warning=False,
                consecutive_anomalies=0,
            )

        normed = ((feat - self._mean) / self._scale).reshape(1, -1)
        raw_score = float(self._model.decision_function(normed)[0])
        if not math.isfinite(raw_score):
            raw_score = 0.0
        max_z = float(np.max(np.abs(normed)))
        # Combine tree isolation score with a 6-sigma bound for small-sample robustness.
        z_excess = max(0.0, (max_z - 6.0) * 0.05)
        anomaly_score = max(0.0, -raw_score, z_excess)
        is_anomalous = raw_score < 0.0 or max_z > 6.0

        self._consecutive = self._consecutive + 1 if is_anomalous else 0
        warning = self._consecutive >= self._trigger_count
        return MotorAnomalyResult(
            ready=True,
            score=round(anomaly_score, 4),
            is_anomalous_window=is_anomalous,
            predictive_warning=warning,
            consecutive_anomalies=self._consecutive,
        )
