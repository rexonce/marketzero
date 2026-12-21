"""Frozen statistical decision rules for DEV-ST-ID-v2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

ALPHA = 0.05
CI_Z = 1.96
PRACTICAL_DELTA = 0.25
C_STAR = 1.5559808476
DELTA_CAL = 0.10


@dataclass(frozen=True)
class PairedSummary:
    n: int
    mean: float
    sd: float
    se: float
    ci_low: float
    ci_high: float
    confidence_level: float = 0.95


def paired_summary(values: Sequence[float]) -> PairedSummary:
    """Frozen normal-form paired CI: mean +/- 1.96*s_D/sqrt(n), ddof=1."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("paired summary requires at least two one-dimensional values")
    if not np.all(np.isfinite(x)):
        raise ValueError("paired summary values must be finite")
    n = int(len(x))
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(n)
    half = CI_Z * se
    return PairedSummary(n=n, mean=mean, sd=sd, se=float(se), ci_low=mean - half, ci_high=mean + half)


def classify_direction(low: float, high: float) -> str:
    if low > 0.0:
        return "POSITIVE"
    if high < 0.0:
        return "NEGATIVE"
    return "INCONCLUSIVE"


def classify_practical_magnitude(low: float, high: float, delta: float = PRACTICAL_DELTA) -> str:
    if low > delta:
        return "POSITIVE-PRACTICAL"
    if high < -delta:
        return "NEGATIVE-PRACTICAL"
    if low >= -delta and high <= delta:
        return "EVIDENCE-OF-NEGLIGIBLE"
    return "NOT-ESTABLISHED"


def calibration_decision(
    *, c_hat: float, ci_low: float, ci_high: float,
    c_star: float = C_STAR, delta_cal: float = DELTA_CAL,
) -> dict:
    """Exact frozen calibration decision using direct C-scale boundaries."""
    lower_boundary = c_star - delta_cal
    upper_boundary = c_star + delta_cal
    e_hat = c_hat - c_star
    e_low = ci_low - c_star
    e_high = ci_high - c_star
    if ci_high < lower_boundary or ci_low > upper_boundary:
        status = "CALIBRATION-FAIL"
    elif ci_low > lower_boundary and ci_high < upper_boundary:
        status = "CALIBRATION-PASS"
    else:
        status = "CALIBRATION-UNCERTAIN"
    return {
        "C_star": float(c_star),
        "delta_cal": float(delta_cal),
        "C_hat": float(c_hat),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "e_hat": float(e_hat),
        "e_ci_low": float(e_low),
        "e_ci_high": float(e_high),
        "status": status,
    }


def pair_abs12_structural_status(low: float) -> str:
    return "LOCAL-INFERENCE-SUFFICIENT" if low > 0.0 else "UNKNOWN"


def geometric_structural_status(success_all_eight_states: bool) -> str:
    return "STRUCTURAL-SHORTCUT" if success_all_eight_states else "UNKNOWN"
