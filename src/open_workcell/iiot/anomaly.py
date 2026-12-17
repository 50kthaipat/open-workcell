from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from sklearn.ensemble import IsolationForest

from open_workcell.core.models import LineTelemetry

SampleInput: TypeAlias = LineTelemetry | Sequence[float]


@dataclass(frozen=True)
class AnomalyResult:
    is_anomaly: bool
    score: float


def _to_feature_row(sample: SampleInput) -> tuple[float, float, float]:
    if isinstance(sample, LineTelemetry):
        return (
            sample.motor_temp_c,
            sample.motor_vibration_rms,
            sample.motor_current_a,
        )
    if len(sample) != 3:
        raise ValueError("Sample must contain (motor_temp_c, motor_vibration_rms, motor_current_a)")
    return (float(sample[0]), float(sample[1]), float(sample[2]))


class MotorAnomalyDetector:
    """Detects abnormal motor temperature, vibration, or current via IsolationForest."""

    def __init__(
        self,
        contamination: float | Literal["auto"] = "auto",
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> None:
        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, samples: Sequence[SampleInput]) -> MotorAnomalyDetector:
        if len(samples) == 0:
            raise ValueError("samples must not be empty")
        matrix = np.asarray([_to_feature_row(sample) for sample in samples], dtype=float)
        self._model.fit(matrix)
        self._is_fitted = True
        return self

    def predict(self, sample: SampleInput) -> AnomalyResult:
        if not self._is_fitted:
            raise RuntimeError("MotorAnomalyDetector must be fitted before prediction")
        row = np.asarray([_to_feature_row(sample)], dtype=float)
        prediction = int(self._model.predict(row)[0])
        score = float(self._model.decision_function(row)[0])
        return AnomalyResult(is_anomaly=(prediction == -1), score=score)
