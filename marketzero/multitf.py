"""Multi-timeframe feature fusion.

The agent trades the BASE timeframe but sees causally-aligned context from
higher timeframes: the 15m trader knows the 1h/4h trend state; the 4h trader
knows whether lower-timeframe momentum confirms. The hard rule: an HTF bar's
features become visible only after that bar has fully closed.

Example (base=15m, htf=4h): the 4h bar 12:00-16:00 is first visible to the
15m bar opening 16:00, because that bar's decision (at its 16:15 close) is the
first one that happens after the 4h close print exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .intraday import TF_MINUTES


def htf_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compact context vector computed on ONE (higher) timeframe.

    Deliberately small and scale-free: trend vs MAs, momentum, vol, range
    position. Each is a function of bars <= i on the HTF."""
    c = df["close"]
    logret = np.log(c / c.shift(1))
    f = pd.DataFrame(index=df.index)
    for w in (20, 50):
        f[f"trend{w}"] = c / c.rolling(w).mean() - 1.0
    f["mom5"] = logret.rolling(5).sum()
    f["vol20"] = logret.rolling(20).std()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi"] = (gain / (gain + loss + 1e-12)) - 0.5
    lo, hi = c.rolling(20).min(), c.rolling(20).max()
    f["range_pos"] = (c - lo) / (hi - lo + 1e-9) - 0.5
    return f.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def align_htf_to_base(htf_feats: pd.DataFrame, base_index: pd.DatetimeIndex,
                      base_tf: str, htf_tf: str) -> pd.DataFrame:
    """Causally forward-align HTF features onto the base bar grid.

    An HTF feature row with bar-open time T becomes visible at the first base
    bar whose close is >= the HTF bar's close; equivalently, we index the row
    by T + htf_dur - base_dur (the earliest visible base-open) and ffill."""
    b, h = TF_MINUTES[base_tf], TF_MINUTES[htf_tf]
    shift = pd.Timedelta(minutes=h - b)
    visible = htf_feats.copy()
    visible.index = visible.index + shift
    aligned = visible.reindex(base_index, method="ffill")
    aligned.columns = [f"{htf_tf}_{c}" for c in htf_feats.columns]
    return aligned.fillna(0.0)


def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Intraday seasonalities: hour-of-day and day-of-week as sin/cos pairs.

    Crypto microstructure is strongly session-dependent (Asia/EU/US hours);
    on daily bars these collapse to constants and are dropped."""
    hour = index.hour + index.minute / 60.0
    dow = index.day_of_week + hour / 24.0
    f = pd.DataFrame(index=index)
    f["tod_sin"] = np.sin(2 * np.pi * hour / 24.0)
    f["tod_cos"] = np.cos(2 * np.pi * hour / 24.0)
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return f


def fused_features(base_df: pd.DataFrame, base_tf: str,
                   htf_dfs: dict[str, pd.DataFrame] | None = None,
                   feat_window: int = 8) -> tuple[pd.DataFrame, pd.Series]:
    """Base-timeframe features + causally fused HTF context + time features.

    Returns (features, log_returns) on the base grid, same contract as
    data.compute_features: row i uses only information available at the close
    of base bar i."""
    from .data import compute_features
    feats, logret = compute_features(base_df, feat_window)
    if TF_MINUTES[base_tf] < 1440:
        feats = pd.concat([feats, time_features(base_df.index)], axis=1)
    for htf_tf, hdf in (htf_dfs or {}).items():
        ctx = htf_context_features(hdf)
        feats = pd.concat([feats, align_htf_to_base(ctx, base_df.index,
                                                    base_tf, htf_tf)], axis=1)
    return feats.fillna(0.0), logret
