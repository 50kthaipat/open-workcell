from __future__ import annotations

import math
from dataclasses import dataclass

from open_workcell.core.models import LineState, OeeSnapshot


@dataclass(frozen=True, slots=True)
class OeeConfig:
    ideal_cycle_time_s: float = 4.0
    scrap_cost_per_part_thb: float = 185.0
    downtime_cost_per_min_thb: float = 420.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.ideal_cycle_time_s) or self.ideal_cycle_time_s <= 0.0:
            raise ValueError("ideal_cycle_time_s must be finite and > 0")
        if not math.isfinite(self.scrap_cost_per_part_thb) or self.scrap_cost_per_part_thb < 0.0:
            raise ValueError("scrap_cost_per_part_thb must be finite and >= 0")
        if (
            not math.isfinite(self.downtime_cost_per_min_thb)
            or self.downtime_cost_per_min_thb < 0.0
        ):
            raise ValueError("downtime_cost_per_min_thb must be finite and >= 0")


class OeeCalculator:
    """Real-time OEE and Thai Baht (THB) cost estimator driven by physical PLC state dwell times."""

    def __init__(self, config: OeeConfig | None = None) -> None:
        self._cfg = config or OeeConfig()
        self._planned_s = 0.0
        self._running_s = 0.0
        self._downtime_s = 0.0
        self._total_parts = 0
        self._good_parts = 0
        self._rejected_parts = 0

    def reset(self) -> None:
        self._planned_s = 0.0
        self._running_s = 0.0
        self._downtime_s = 0.0
        self._total_parts = 0
        self._good_parts = 0
        self._rejected_parts = 0

    def update(
        self,
        *,
        state: LineState,
        dt_s: float,
        total_parts: int,
        good_parts: int,
        rejected_parts: int,
    ) -> OeeSnapshot:
        raw_dt = float(dt_s)
        step = max(0.0, raw_dt) if math.isfinite(raw_dt) else 0.0
        if state == LineState.AUTO_RUN:
            self._planned_s += step
            self._running_s += step
        elif state in (LineState.FAULT, LineState.E_STOP, LineState.PAUSE):
            self._planned_s += step
            self._downtime_s += step

        self._total_parts = max(0, int(total_parts))
        self._good_parts = max(0, int(good_parts))
        self._rejected_parts = max(0, int(rejected_parts))
        return self.snapshot()

    def snapshot(self) -> OeeSnapshot:
        availability = (
            min(1.0, self._running_s / self._planned_s) if self._planned_s > 1e-6 else 1.0
        )
        performance = (
            min(1.0, (self._total_parts * self._cfg.ideal_cycle_time_s) / self._running_s)
            if self._running_s > 1e-6
            else 0.0
        )
        quality = min(1.0, self._good_parts / self._total_parts) if self._total_parts > 0 else 1.0
        oee = max(0.0, min(1.0, availability * performance * quality))
        scrap_cost = self._rejected_parts * self._cfg.scrap_cost_per_part_thb
        downtime_cost = (self._downtime_s / 60.0) * self._cfg.downtime_cost_per_min_thb
        return OeeSnapshot(
            availability=round(availability, 4),
            performance=round(performance, 4),
            quality=round(quality, 4),
            oee=round(oee, 4),
            total_parts=self._total_parts,
            good_parts=self._good_parts,
            rejected_parts=self._rejected_parts,
            scrap_cost_thb=round(scrap_cost, 2),
            downtime_cost_thb=round(downtime_cost, 2),
        )
