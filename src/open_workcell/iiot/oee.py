from __future__ import annotations

from open_workcell.core.models import OeeSnapshot


class OeeCalculator:
    """Computes industrial OEE metrics and THB scrap/downtime costs."""

    def __init__(
        self,
        scrap_cost_per_part_thb: float = 0.0,
        downtime_cost_per_hour_thb: float = 0.0,
    ) -> None:
        if scrap_cost_per_part_thb < 0.0:
            raise ValueError("scrap_cost_per_part_thb must be non-negative")
        if downtime_cost_per_hour_thb < 0.0:
            raise ValueError("downtime_cost_per_hour_thb must be non-negative")
        self._scrap_cost_per_part_thb = scrap_cost_per_part_thb
        self._downtime_cost_per_hour_thb = downtime_cost_per_hour_thb

    def calculate(
        self,
        planned_production_time_s: float,
        downtime_s: float,
        ideal_cycle_time_s: float,
        good_parts: int,
        rejected_parts: int,
    ) -> OeeSnapshot:
        if planned_production_time_s < 0.0:
            raise ValueError("planned_production_time_s must be non-negative")
        if downtime_s < 0.0:
            raise ValueError("downtime_s must be non-negative")
        if ideal_cycle_time_s < 0.0:
            raise ValueError("ideal_cycle_time_s must be non-negative")
        if good_parts < 0 or rejected_parts < 0:
            raise ValueError("part counts must be non-negative")

        operating_time_s = max(0.0, planned_production_time_s - downtime_s)
        total_parts = good_parts + rejected_parts

        availability = (
            operating_time_s / planned_production_time_s
            if planned_production_time_s > 0.0
            else 0.0
        )
        performance = (
            min(1.0, (ideal_cycle_time_s * total_parts) / operating_time_s)
            if operating_time_s > 0.0 and total_parts > 0 and ideal_cycle_time_s > 0.0
            else 0.0
        )
        quality = good_parts / total_parts if total_parts > 0 else 0.0
        oee = availability * performance * quality

        scrap_cost_thb = rejected_parts * self._scrap_cost_per_part_thb
        downtime_cost_thb = (downtime_s / 3600.0) * self._downtime_cost_per_hour_thb

        return OeeSnapshot(
            availability=availability,
            performance=performance,
            quality=quality,
            oee=oee,
            scrap_cost_thb=scrap_cost_thb,
            downtime_cost_thb=downtime_cost_thb,
        )
