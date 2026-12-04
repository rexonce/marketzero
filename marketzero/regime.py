"""Regime slicing: bull / bear / chop decomposition of test results.

The blueprint's anti-overfitting rule: results must be reported per regime,
and a strategy FAILS if any single regime block draws down more than 25%,
regardless of how attractive the average looks. Regimes are classified with
a simple causal trend filter on the asset itself: price vs its 200-bar mean
direction over a slow window (in bar units, so it adapts to the timeframe).
"""
from __future__ import annotations

import numpy as np

from . import metrics as M


def classify_regimes(mu: np.ndarray, window: int = 200,
                     band: float = 0.05) -> np.ndarray:
    """Per-bar regime labels from the asset's own realized history.

    trend_t = sum of the last `window` log-returns (total move over the
    window). bull if trend > +band, bear if trend < -band, else chop.
    band is in log units over the window: 0.05 means ~5% per 200 bars.
    Labels at row t use data through t only (causal)."""
    mu = np.asarray(mu, dtype=np.float64)
    trend = np.convolve(mu, np.ones(window), mode="full")[:len(mu)]
    # np.convolve full-mode misaligns; do it with cumsum instead (causal)
    cs = np.concatenate([[0.0], np.cumsum(mu)])
    trend = np.zeros_like(mu)
    for t in range(len(mu)):
        lo = max(0, t - window + 1)
        trend[t] = cs[t + 1] - cs[lo]
    labels = np.zeros(len(mu), dtype=int)      # 0=chop, 1=bull, 2=bear
    labels[trend > band] = 1
    labels[trend < -band] = 2
    return labels


def regime_report(returns: np.ndarray, mu: np.ndarray,
                  positions: np.ndarray | None = None,
                  periods: int = 365,
                  window: int = 200) -> dict:
    """Per-regime performance breakdown + the blueprint's fail rule.

    Contract: returns/mu/(positions) are the SAME aligned per-bar arrays
    (pad or slice before calling). Returns dict keyed by regime with
    summary stats, plus the fail rule: any regime block with maxDD > 25%
    fails the strategy regardless of the average."""
    returns = np.asarray(returns, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    assert len(returns) == len(mu), "returns/mu must be aligned same-length"
    labels = classify_regimes(mu, window=window)
    names = {0: "chop", 1: "bull", 2: "bear"}
    out = {}
    fails = []
    for code, name in names.items():
        mask = labels == code
        if mask.sum() < 10:
            out[name] = {"n_bars": int(mask.sum()), "note": "too few bars"}
            continue
        pos = positions[mask] if positions is not None else None
        s = M.summary(returns[mask], periods=periods, positions=pos)
        s["n_bars"] = int(mask.sum())
        out[name] = s
        if s["max_drawdown"] > 0.25:
            fails.append(f"{name}: maxDD {s['max_drawdown']:.1%} > 25%")
    out["fail_blocks"] = fails
    out["passes_blueprint_rule"] = len(fails) == 0
    return out
