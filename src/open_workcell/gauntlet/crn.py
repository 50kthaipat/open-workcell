from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Literal

from scipy.stats import binomtest


@dataclass(frozen=True, slots=True)
class PairedComparisonResult:
    verdict: Literal["BETTER", "WORSE", "INDISTINGUISHABLE"]
    p_value: float
    n01_candidate_wins: int
    n10_baseline_wins: int
    baseline_rate: float
    candidate_rate: float


def derive_episode_seed(suite_key: str, tier: str, episode_idx: int) -> int:
    """Derive a deterministic 32-bit HMAC-SHA256 seed for Common Random Numbers (CRN)."""
    digest = hmac.new(
        suite_key.encode("utf-8"),
        f"{tier}:{episode_idx}".encode(),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def compare_paired_runs(
    baseline_outcomes: list[bool],
    candidate_outcomes: list[bool],
    *,
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Exact two-sided binomial McNemar test on paired CRN episode outcomes."""
    if len(baseline_outcomes) != len(candidate_outcomes):
        raise ValueError("Baseline and candidate outcome lists must have identical length")
    if not baseline_outcomes:
        raise ValueError("Outcome lists must be non-empty")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")

    n = len(baseline_outcomes)
    n01 = sum(
        1 for b, c in zip(baseline_outcomes, candidate_outcomes, strict=True) if (not b) and c
    )
    n10 = sum(
        1 for b, c in zip(baseline_outcomes, candidate_outcomes, strict=True) if b and (not c)
    )
    base_rate = sum(1 for b in baseline_outcomes if b) / n
    cand_rate = sum(1 for c in candidate_outcomes if c) / n

    discordant = n01 + n10
    if discordant == 0:
        return PairedComparisonResult(
            verdict="INDISTINGUISHABLE",
            p_value=1.0,
            n01_candidate_wins=0,
            n10_baseline_wins=0,
            baseline_rate=round(base_rate, 4),
            candidate_rate=round(cand_rate, 4),
        )

    p_val = float(binomtest(n01, discordant, 0.5, alternative="two-sided").pvalue)
    verdict = _resolve_verdict(p_val, alpha, n01, n10)

    return PairedComparisonResult(
        verdict=verdict,
        p_value=round(p_val, 6),
        n01_candidate_wins=n01,
        n10_baseline_wins=n10,
        baseline_rate=round(base_rate, 4),
        candidate_rate=round(cand_rate, 4),
    )


def _resolve_verdict(
    p_val: float,
    alpha: float,
    n01: int,
    n10: int,
) -> Literal["BETTER", "WORSE", "INDISTINGUISHABLE"]:
    if p_val >= alpha:
        return "INDISTINGUISHABLE"
    return "BETTER" if n01 > n10 else "WORSE"
