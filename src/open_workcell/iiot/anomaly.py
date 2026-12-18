from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest

from open_workcell.core.models import PlantSensorFrame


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


def extract_motor_features(sensors: PlantSensorFrame) -> NDArray[np.float64]:
    """Build the 4D PdM feature vector from live MuJoCo motor/accelerometer telemetry."""
    speed_denom = max(0.05, abs(float(sensors.belt_speed_mps)))
    torque_per_speed = abs(float(sensors.motor_torque_nm)) / speed_denom
    vec = np.array(
        [
            float(sensors.motor_temp_c),
            float(sensors.motor_vibration_mms),
            float(sensors.motor_current_a),
            float(torque_per_speed),
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(vec)):
        return np.zeros(4, dtype=np.float64)
    return vec


class MotorAnomalyDetector:
    """Online IsolationForest detector on live MuJoCo motor telemetry with hysteresis."""

    def __init__(self, config: MotorAnomalyConfig | None = None) -> None:
        self._cfg = config or MotorAnomalyConfig()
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

    def fit_baseline(self, frames: list[PlantSensorFrame]) -> None:
        if len(frames) < self._cfg.min_baseline_samples:
            raise ValueError(
                f"Need at least {self._cfg.min_baseline_samples} baseline frames, got {len(frames)}"
            )
        matrix = np.vstack([extract_motor_features(f) for f in frames])
        self._fit_matrix(matrix)

    def _fit_matrix(self, matrix: NDArray[np.float64]) -> None:
        self._mean = np.mean(matrix, axis=0)
        std = np.std(matrix, axis=0)
        self._scale = np.where(std > 1e-4, std, 1.0)
        normed = (matrix - self._mean) / self._scale
        model = IsolationForest(
            n_estimators=self._cfg.n_estimators,
            contamination=cast(Any, self._cfg.contamination),
            random_state=self._cfg.random_state,
        )
        model.fit(normed)
        self._model = model
        self._consecutive = 0

    def observe(
        self, sensors: PlantSensorFrame, *, collect_baseline: bool = True
    ) -> MotorAnomalyResult:
        feat = extract_motor_features(sensors)
        if self._model is None:
            if collect_baseline:
                self._baseline.append(feat)
                if len(self._baseline) >= self._cfg.min_baseline_samples:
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
        # Invert so positive scores indicate stronger anomaly severity for OT/HMI display.
        anomaly_score = max(0.0, -raw_score)
        is_anomalous = raw_score < 0.0

        self._consecutive = self._consecutive + 1 if is_anomalous else 0
        warning = self._consecutive >= self._cfg.consecutive_trigger
        return MotorAnomalyResult(
            ready=True,
            score=round(anomaly_score, 4),
            is_anomalous_window=is_anomalous,
            predictive_warning=warning,
            consecutive_anomalies=self._consecutive,
        )
