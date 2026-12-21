"""FMRB-3 combination-aware noise-controlled meta-research benchmark.

Implements the frozen `FMRB3-COMBO-EB-v1.0` protocol: causal monthly
prediction pipelines, strictly causal forecast combinations, complete ex-post
feedback, contextual transfer with fixed or empirical-Bayes shrinkage, and
dependence-aware paired inference. This module is a predictive research
benchmark only; it has no trading or execution semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PROTOCOL_VERSION = "FMRB3-COMBO-EB-v1.0"
TRAIN_BARS = 2160
CONTEXT_BARS = 1080
REGIME_BARS = 180
RIDGE_ALPHA = 10.0
CONTEXT_RIDGE_ALPHA = 25.0
MIN_CONTEXT_OBS = 24
ASSET_RESIDUAL_SHRINKAGE = 6.0
MARGIN = 0.005
BOOTSTRAP_REPLICATES = 10_000
CANDIDATE_AUDIT_SHA256 = "3d36fd9b428925f09a116e61f8f5253c476a8c3262d33954212054ce2b3effa6"
LISTING_SCAN_SHA256 = "e74a061ccbfdad0f796b41e414033af75d3bf9c39eb7bde84ae7b155989a18c0"
ENTRY_MAP_SHA256 = "b5e3c7b8f29273480e0ea01419a33d5c409176c6146bd8d94ddb3e94feea8941"

DEVELOPMENT_ASSETS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT",
    "DOGEUSDT", "TRXUSDT", "LINKUSDT", "LTCUSDT", "ATOMUSDT", "ETCUSDT",
    "XLMUSDT", "NEOUSDT", "AVAXUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT",
]

VALIDATION_CANDIDATES = [
    '1000CATUSDT', '1000SATSUSDT', '1MBABYDOGEUSDT', 'ACEUSDT', 'ACTUSDT', 'AEVOUSDT',
    'AIUSDT', 'ALPINEUSDT', 'ALTUSDT', 'APEUSDT', 'APTUSDT', 'ARBUSDT',
    'ARKMUSDT', 'ARKUSDT', 'ASTRUSDT', 'AXLUSDT', 'BANANAUSDT', 'BBUSDT',
    'BEAMXUSDT', 'BLURUSDT', 'BOMEUSDT', 'BONKUSDT', 'CATIUSDT', 'CETUSUSDT',
    'COWUSDT', 'CYBERUSDT', 'DOGSUSDT', 'DYMUSDT', 'EDUUSDT', 'EIGENUSDT',
    'ENAUSDT', 'ETHFIUSDT', 'FLOKIUSDT', 'GASUSDT', 'GMTUSDT', 'GMXUSDT',
    'GNSUSDT', 'GUSDT', 'HMSTRUSDT', 'IDUSDT', 'IOUSDT', 'IQUSDT',
    'JTOUSDT', 'JUPUSDT', 'KAIAUSDT', 'LDOUSDT', 'LISTAUSDT', 'LQTYUSDT',
    'LUMIAUSDT', 'LUNCUSDT', 'MAGICUSDT', 'MANTAUSDT', 'MAVUSDT', 'MEMEUSDT',
    'METISUSDT', 'MEUSDT', 'MOVEUSDT', 'NEIROUSDT', 'NOTUSDT', 'OPUSDT',
    'ORCAUSDT', 'ORDIUSDT', 'OSMOUSDT', 'PENDLEUSDT', 'PENGUUSDT', 'PEPEUSDT',
    'PIXELUSDT', 'POLUSDT', 'POLYXUSDT', 'PORTALUSDT', 'PYTHUSDT', 'RENDERUSDT',
    'REZUSDT', 'RONINUSDT', 'RPLUSDT', 'SAGAUSDT', 'SCRUSDT', 'SEIUSDT',
    'SSVUSDT', 'STRKUSDT', 'SUIUSDT', 'SYNUSDT', 'TAOUSDT', 'THEUSDT',
    'TIAUSDT', 'TNSRUSDT', 'TURBOUSDT', 'TUSDT', 'USTCUSDT', 'USUALUSDT',
    'VANAUSDT', 'WIFUSDT', 'WLDUSDT', 'WOOUSDT', 'WUSDT', 'XAIUSDT',
    'ZKUSDT', 'ZROUSDT',
]
ATOMIC_ACTIONS = [
    "simple_rev18",
    "simple_closepos",
    "meanrev_ridge",
    "micro_ridge",
    "marketrel_ridge",
    "all_ridge",
]

COMBINATION_SPECS = {
    "zmean_all": ATOMIC_ACTIONS,
    "zmean_ridges": ["meanrev_ridge", "micro_ridge", "marketrel_ridge", "all_ridge"],
    "zmean_simple": ["simple_rev18", "simple_closepos"],
    "zmean_rev_marketrel": ["simple_rev18", "marketrel_ridge"],
    "zmean_rev_closepos_marketrel": ["simple_rev18", "simple_closepos", "marketrel_ridge"],
}
COMBINATION_ACTIONS = list(COMBINATION_SPECS)
ACTIONS = ATOMIC_ACTIONS + COMBINATION_ACTIONS
PRIMARY_COMBO_ACTION = "zmean_rev_closepos_marketrel"
FULL_ACTIONS = list(ACTIONS)

VALIDATION_ENTRY_MONTHS = {
    '1000CATUSDT': '2026-01',
    '1000SATSUSDT': '2025-01',
    '1MBABYDOGEUSDT': '2025-10',
    'ACEUSDT': '2025-01',
    'ACTUSDT': '2025-12',
    'AEVOUSDT': '2025-04',
    'AIUSDT': '2025-01',
    'ALPINEUSDT': '2024-01',
    'ALTUSDT': '2025-02',
    'APEUSDT': '2024-01',
    'APTUSDT': '2024-01',
    'ARBUSDT': '2024-04',
    'ARKMUSDT': '2024-08',
    'ARKUSDT': '2024-10',
    'ASTRUSDT': '2024-01',
    'AXLUSDT': '2025-03',
    'BANANAUSDT': '2025-08',
    'BBUSDT': '2025-06',
    'BEAMXUSDT': '2024-12',
    'BLURUSDT': '2024-12',
    'BOMEUSDT': '2025-04',
    'BONKUSDT': '2025-01',
    'CATIUSDT': '2025-10',
    'CETUSUSDT': '2025-12',
    'COWUSDT': '2025-12',
    'CYBERUSDT': '2024-09',
    'DOGSUSDT': '2025-09',
    'DYMUSDT': '2025-03',
    'EDUUSDT': '2024-05',
    'EIGENUSDT': '2025-10',
    'ENAUSDT': '2025-04',
    'ETHFIUSDT': '2025-04',
    'FLOKIUSDT': '2024-05',
    'GASUSDT': '2024-04',
    'GMTUSDT': '2024-01',
    'GMXUSDT': '2024-01',
    'GNSUSDT': '2024-03',
    'GUSDT': '2025-08',
    'HMSTRUSDT': '2025-10',
    'IDUSDT': '2024-04',
    'IOUSDT': '2025-07',
    'IQUSDT': '2024-10',
    'JTOUSDT': '2025-01',
    'JUPUSDT': '2025-02',
    'KAIAUSDT': '2025-11',
    'LDOUSDT': '2024-01',
    'LISTAUSDT': '2025-07',
    'LQTYUSDT': '2024-03',
    'LUMIAUSDT': '2025-11',
    'LUNCUSDT': '2024-01',
    'MAGICUSDT': '2024-01',
    'MANTAUSDT': '2025-02',
    'MAVUSDT': '2024-07',
    'MEMEUSDT': '2024-11',
    'METISUSDT': '2025-04',
    'MEUSDT': '2026-01',
    'MOVEUSDT': '2026-01',
    'NEIROUSDT': '2025-10',
    'NOTUSDT': '2025-06',
    'OPUSDT': '2024-01',
    'ORCAUSDT': '2026-01',
    'ORDIUSDT': '2024-12',
    'OSMOUSDT': '2024-01',
    'PENDLEUSDT': '2024-07',
    'PENGUUSDT': '2026-01',
    'PEPEUSDT': '2024-05',
    'PIXELUSDT': '2025-03',
    'POLUSDT': '2025-10',
    'POLYXUSDT': '2024-01',
    'PORTALUSDT': '2025-03',
    'PYTHUSDT': '2025-02',
    'RENDERUSDT': '2025-08',
    'REZUSDT': '2025-05',
    'RONINUSDT': '2025-02',
    'RPLUSDT': '2024-02',
    'SAGAUSDT': '2025-05',
    'SCRUSDT': '2025-11',
    'SEIUSDT': '2024-09',
    'SSVUSDT': '2024-03',
    'STRKUSDT': '2025-03',
    'SUIUSDT': '2024-05',
    'SYNUSDT': '2024-03',
    'TAOUSDT': '2025-05',
    'THEUSDT': '2025-12',
    'TIAUSDT': '2024-11',
    'TNSRUSDT': '2025-05',
    'TURBOUSDT': '2025-10',
    'TUSDT': '2024-01',
    'USTCUSDT': '2024-04',
    'USUALUSDT': '2025-12',
    'VANAUSDT': '2026-01',
    'WIFUSDT': '2025-04',
    'WLDUSDT': '2024-08',
    'WOOUSDT': '2024-01',
    'WUSDT': '2025-04',
    'XAIUSDT': '2025-02',
    'ZKUSDT': '2025-07',
    'ZROUSDT': '2025-07',
}

FEATURE_GROUPS = {
    "meanrev_ridge": ["ret1", "ret3", "ret6", "ret18"],
    "micro_ridge": ["parkinson_vol", "amihud", "dvol_ratio", "close_pos", "vol_ratio"],
    "marketrel_ridge": ["idio_ret5", "idio_ret20", "ret6", "ret18"],
}
FEATURE_GROUPS["all_ridge"] = list(dict.fromkeys(
    FEATURE_GROUPS["meanrev_ridge"] + FEATURE_GROUPS["micro_ridge"] + FEATURE_GROUPS["marketrel_ridge"]
))

GRID_START = "2020-01-01"
GRID_END = "2026-12-01"
QUALITY_START = "2022-01-01"
QUALITY_END = "2026-12-01"
TRAIN_MONTHS = pd.period_range("2022-01", "2026-11", freq="M")
VALIDATION_MONTHS = pd.period_range("2024-01", "2026-11", freq="M")


def cache_name(symbol: str) -> str:
    return f"{symbol.lower()}_4h.csv"


def read_symbol_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    need = ["open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns {missing}")
    df = df[need].sort_index()
    return df[~df.index.duplicated(keep="last")]


@dataclass
class FMRBPanel:
    dates: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    development_mask: np.ndarray

    @property
    def asset_index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.symbols)}


def load_panel(data_dir: Path | str, symbols: list[str], start: str = GRID_START, end: str = GRID_END) -> FMRBPanel:
    data_dir = Path(data_dir)
    grid = pd.date_range(start, end, freq="4h", inclusive="left")
    T, N = len(grid), len(symbols)
    shape = (T, N)
    op = np.full(shape, np.nan)
    hi = np.full(shape, np.nan)
    lo = np.full(shape, np.nan)
    cl = np.full(shape, np.nan)
    vo = np.full(shape, np.nan)
    for k, sym in enumerate(symbols):
        df = read_symbol_csv(data_dir / cache_name(sym))
        # Binance kline files are indexed by bar OPEN time. The protocol is
        # defined at completed-bar closes, so shift every canonical row by one
        # 4h bar before aligning it to the causal panel grid.
        df.index = df.index + pd.Timedelta(hours=4)
        df = df.reindex(grid)
        op[:, k] = df["open"].to_numpy(dtype=float)
        hi[:, k] = df["high"].to_numpy(dtype=float)
        lo[:, k] = df["low"].to_numpy(dtype=float)
        cl[:, k] = df["close"].to_numpy(dtype=float)
        vo[:, k] = df["volume"].to_numpy(dtype=float)
    dev = np.array([s in DEVELOPMENT_ASSETS for s in symbols], dtype=bool)
    return FMRBPanel(grid, list(symbols), op, hi, lo, cl, vo, dev)


def audit_candidate_quality(df: pd.DataFrame, first_actual: pd.Timestamp) -> tuple[bool, list[str], dict]:
    """Asset-specific outcome-blind quality audit for FMRB-3 raw candidates."""
    df = df.copy()
    df.index = df.index + pd.Timedelta(hours=4)
    if first_actual.tzinfo is not None:
        first_actual = first_actual.tz_convert(None)
    entry = None
    eligible = first_actual + pd.Timedelta(days=361)
    for month in VALIDATION_MONTHS:
        if month.start_time >= eligible:
            entry = month
            break
    reasons: list[str] = []
    if len(df) == 0:
        return False, ["empty"], {"coverage": 0.0, "max_gap_bars": 0, "min_episode_coverage": 0.0, "rows": 0}

    boundary_origin = max(first_actual + pd.Timedelta(hours=4), pd.Timestamp("2022-01-01 04:00"))
    epoch = pd.Timestamp("2020-01-01")
    elapsed_bars = (boundary_origin - epoch) / pd.Timedelta(hours=4)
    start = epoch + int(np.ceil(elapsed_bars)) * pd.Timedelta(hours=4)
    end = pd.Timestamp(QUALITY_END)
    grid = pd.date_range(start, end, freq="4h", inclusive="left")
    present = grid.isin(df.index)
    coverage = float(present.mean())
    run = max_gap = 0
    for ok in present:
        run = 0 if ok else run + 1
        max_gap = max(max_gap, run)
    if coverage < 0.98:
        reasons.append("coverage_below_0.98_since_listing_or_2022")
    if max_gap > 12:
        reasons.append("max_gap_above_12_bars")
    if not (df[["open", "high", "low", "close"]] > 0).all().all():
        reasons.append("nonpositive_ohlc")
    if (df["volume"] < 0).any():
        reasons.append("negative_volume")

    episode_min = 1.0
    training_coverage = 0.0
    median_dv = 0.0
    return_vol = 0.0
    validation_episodes = 0
    if entry is None:
        reasons.append("no_validation_entry_before_end")
    else:
        validation_episodes = sum(1 for month in VALIDATION_MONTHS if month >= entry)
        for month in VALIDATION_MONTHS:
            if month < entry:
                continue
            expected = len(pd.date_range(month.start_time, (month + 1).start_time, freq="4h", inclusive="left"))
            observed = len(df[(df.index >= month.start_time) & (df.index < (month + 1).start_time)])
            episode_min = min(episode_min, observed / expected)
        if episode_min < 0.90:
            reasons.append("episode_coverage_below_0.90")

        training_end = entry.start_time
        training_start = training_end - pd.Timedelta(hours=4 * TRAIN_BARS)
        training_grid = pd.date_range(training_start, training_end, freq="4h", inclusive="left")
        hist = df.reindex(training_grid)
        close = hist.close.to_numpy(dtype=float)
        volume = hist.volume.to_numpy(dtype=float)
        dollar_volume = close * volume
        training_coverage = float(np.isfinite(close).mean())
        median_dv = float(np.nanmedian(dollar_volume)) if np.isfinite(dollar_volume).any() else 0.0
        returns = np.log(close[1:] / close[:-1])
        return_vol = float(np.nanstd(returns)) if np.isfinite(returns).sum() > 10 else 0.0
        if training_coverage < 0.98:
            reasons.append("training_window_coverage_below_0.98")
        if median_dv < 100_000:
            reasons.append("training_median_dollar_volume_below_100k")
        if return_vol < 0.005:
            reasons.append("training_return_volatility_below_0.005")

    stats = {
        "coverage": coverage,
        "max_gap_bars": int(max_gap),
        "min_episode_coverage": episode_min,
        "rows": int(len(df)),
        "entry_month": str(entry) if entry is not None else "",
        "validation_episodes": validation_episodes,
        "training_coverage": training_coverage,
        "training_median_dollar_volume": median_dv,
        "training_return_volatility": return_vol,
    }
    return not reasons, reasons, stats


def _shift(a: np.ndarray, periods: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    if periods > 0:
        out[periods:] = a[:-periods]
    elif periods < 0:
        out[:periods] = a[-periods:]
    else:
        out[:] = a
    return out


def _nanmean_exclude(x: np.ndarray, reference_mask: np.ndarray) -> np.ndarray:
    """Columnwise reference mean excluding each target asset when in reference."""
    ref = x[:, reference_mask]
    valid = np.isfinite(ref)
    total = np.where(valid, ref, 0.0).sum(axis=1)
    count = valid.sum(axis=1)
    out = np.full_like(x, np.nan, dtype=float)
    for j in range(x.shape[1]):
        if reference_mask[j]:
            ex_sum = total - np.where(np.isfinite(x[:, j]), x[:, j], 0.0)
            ex_count = count - np.isfinite(x[:, j]).astype(int)
            out[:, j] = np.where(ex_count > 0, ex_sum / np.maximum(ex_count, 1), np.nan)
        else:
            out[:, j] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out


def compute_feature_matrices(panel: FMRBPanel) -> dict[str, np.ndarray]:
    cl, hi, lo, op, vo = panel.close, panel.high, panel.low, panel.open, panel.volume
    bret = np.log(cl / _shift(cl, 1))
    feats: dict[str, np.ndarray] = {"ret1": bret}
    for k in (3, 5, 6, 18, 20):
        feats[f"ret{k}"] = np.log(cl / _shift(cl, k))

    fret = np.log(_shift(cl, -1) / cl)
    ref_fret = _nanmean_exclude(fret, panel.development_mask)
    feats["target"] = fret - ref_fret
    feats["reference_bret"] = _nanmean_exclude(bret, panel.development_mask)

    ref5 = _nanmean_exclude(feats["ret5"], panel.development_mask)
    ref20 = _nanmean_exclude(feats["ret20"], panel.development_mask)
    feats["idio_ret5"] = feats["ret5"] - ref5
    feats["idio_ret20"] = feats["ret20"] - ref20

    dvol = vo * cl
    dvol_ma20 = pd.DataFrame(dvol).rolling(20, min_periods=1).mean().to_numpy(dtype=float)
    feats["dvol_ratio"] = np.log((dvol + 1.0) / (dvol_ma20 + 1.0))
    feats["close_pos"] = (cl - lo) / (hi - lo + 1e-12) - 0.5
    log_hl = np.log(np.maximum(hi / lo, 1.0))
    feats["parkinson_vol"] = np.sqrt(np.maximum(0.0, (log_hl ** 2) / (4.0 * np.log(2.0))))
    feats["amihud"] = np.log1p(np.abs(bret) / (dvol * 1e-6 + 1.0))
    rdf = pd.DataFrame(bret)
    std5 = rdf.rolling(5, min_periods=3).std().to_numpy(dtype=float)
    std20 = rdf.rolling(20, min_periods=10).std().to_numpy(dtype=float)
    feats["vol_ratio"] = np.clip(std5 / np.maximum(std20, 1e-4), 0.0, 5.0)
    # Missing bars remain missing. They must not be silently converted into
    # zero returns or flat-price microstructure evidence; ridge fitting and
    # rank-IC scoring explicitly drop non-finite rows instead.
    return feats


def month_positions(dates: pd.DatetimeIndex, months=TRAIN_MONTHS) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for per in months:
        st = per.start_time
        en = (per + 1).start_time
        sti = int(dates.get_loc(st))
        try:
            eni = int(dates.get_loc(en))
        except KeyError:
            if en != dates[-1] + pd.Timedelta(hours=4):
                raise
            eni = len(dates)
        out[str(per)] = (sti, eni)
    return out


def spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 30:
        return float("nan")
    xs = pd.Series(x[ok]).rank().to_numpy(dtype=float)
    ys = pd.Series(y[ok]).rank().to_numpy(dtype=float)
    if xs.std() == 0 or ys.std() == 0:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def _fit_ridge_predict_with_scale(feats: dict[str, np.ndarray], names: list[str], ai: int,
                                  train_pos: np.ndarray, pred_pos: np.ndarray) -> tuple[np.ndarray, float, float, int]:
    xtr = np.stack([feats[n][train_pos, ai] for n in names], axis=1)
    ytr = feats["target"][train_pos, ai]
    ok = np.isfinite(xtr).all(axis=1) & np.isfinite(ytr)
    xtr, ytr = xtr[ok], ytr[ok]
    xp = np.stack([feats[n][pred_pos, ai] for n in names], axis=1)
    pred = np.full(len(pred_pos), np.nan)
    if len(ytr) < 500:
        return pred, float("nan"), float("nan"), 0
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0) + 1e-8
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    model.fit((xtr - mu) / sd, ytr)
    okp = np.isfinite(xp).all(axis=1)
    if okp.any():
        pred[okp] = model.predict((xp[okp] - mu) / sd)
    train_pred = model.predict((xtr - mu) / sd)
    scale_mu = float(np.mean(train_pred))
    scale_sd = float(np.std(train_pred)) + 1e-8
    return pred, scale_mu, scale_sd, int(len(train_pred))


def pipeline_scaled_predictions(action: str, feats: dict[str, np.ndarray], ai: int,
                                start: int, stop_exclusive: int) -> np.ndarray:
    """Causal training-window z-scored pipeline predictions for combinations."""
    pred_pos = np.arange(start, stop_exclusive)
    # Ridge labels at train_pos are fully realized before the episode. Simple
    # deterministic signals have no forward label, so their scaling window can
    # and must include the latest completed pre-episode bar.
    train_pos = np.arange(start - TRAIN_BARS - 1, start - 1)
    signal_scale_pos = np.arange(start - TRAIN_BARS, start)
    if train_pos[0] < 0:
        return np.full(len(pred_pos), np.nan)
    if action == "simple_rev18":
        raw = -feats["ret18"][pred_pos, ai]
        train = -feats["ret18"][signal_scale_pos, ai]
        ok = np.isfinite(train)
        if ok.sum() < 100:
            return np.full(len(pred_pos), np.nan)
        mu = float(np.nanmean(train))
        sd = float(np.nanstd(train)) + 1e-8
        nscale = int(ok.sum())
    elif action == "simple_closepos":
        raw = -feats["close_pos"][pred_pos, ai]
        train = -feats["close_pos"][signal_scale_pos, ai]
        ok = np.isfinite(train)
        if ok.sum() < 100:
            return np.full(len(pred_pos), np.nan)
        mu = float(np.nanmean(train))
        sd = float(np.nanstd(train)) + 1e-8
        nscale = int(ok.sum())
    elif action in FEATURE_GROUPS:
        raw, mu, sd, nscale = _fit_ridge_predict_with_scale(
            feats, FEATURE_GROUPS[action], ai, train_pos, pred_pos
        )
        if nscale < 100 or not np.isfinite(mu) or not np.isfinite(sd):
            return np.full(len(pred_pos), np.nan)
    else:
        raise ValueError(f"unknown atomic pipeline action: {action}")
    return (raw - mu) / sd


def combination_predictions(parts: list[str], atomic_scaled: dict[str, np.ndarray]) -> np.ndarray:
    arr = np.stack([atomic_scaled[a] for a in parts], axis=0)
    finite = np.isfinite(arr).sum(axis=0)
    out = np.full(arr.shape[1], np.nan)
    ok = finite >= 2
    if ok.any():
        out[ok] = np.nanmean(arr[:, ok], axis=0)
    return out


def context_vector(panel: FMRBPanel, feats: dict[str, np.ndarray], ai: int, start: int) -> np.ndarray:
    lo = max(0, start - CONTEXT_BARS)
    sl = slice(lo, start)
    close = panel.close[sl, ai]
    volume = panel.volume[sl, ai]
    bret = feats["ret1"][sl, ai]
    ref = feats["reference_bret"][sl, ai]
    dvol = close * volume
    finite = np.isfinite(dvol) & (dvol > 0)
    log_dvol = float(np.log(np.median(dvol[finite]))) if finite.any() else 0.0
    finite_ret = np.isfinite(bret)
    retvol = float(np.nanstd(bret)) if finite_ret.sum() > 10 else 0.0
    x = bret[1:]
    y = bret[:-1]
    ok = np.isfinite(x) & np.isfinite(y)
    lag1 = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 20 and x[ok].std() and y[ok].std() else 0.0
    okm = np.isfinite(bret) & np.isfinite(ref)
    mktcorr = float(np.corrcoef(bret[okm], ref[okm])[0, 1]) if okm.sum() > 20 and bret[okm].std() and ref[okm].std() else 0.0
    rlo = max(0, start - REGIME_BARS)
    rref = feats["reference_bret"][rlo:start, ai]
    mktvol = float(np.nanstd(rref)) if np.isfinite(rref).sum() > 10 else 0.0
    # Log returns add over time, so the trailing reference-market log return
    # is simply their causal sum. This also inherits the target-excluding
    # reference construction used elsewhere in the protocol.
    mktret = float(np.nansum(rref)) if np.isfinite(rref).sum() > 10 else 0.0
    return np.array([log_dvol, retvol, lag1, mktcorr, mktvol, mktret], dtype=float)


def compute_asset_rows(panel: FMRBPanel, feats: dict[str, np.ndarray], symbol: str) -> list[dict]:
    ai = panel.asset_index[symbol]
    if symbol in DEVELOPMENT_ASSETS:
        months = list(TRAIN_MONTHS)
    else:
        entry = pd.Period(VALIDATION_ENTRY_MONTHS[symbol], freq="M")
        months = [month for month in VALIDATION_MONTHS if month >= entry]
    positions = month_positions(panel.dates, months)
    rows: list[dict] = []
    for month, (st, en) in positions.items():
        # Prediction timestamps end one bar before the month boundary so each
        # target close is fully inside the completed episode.
        stop = en - 1
        ctx = context_vector(panel, feats, ai, st)
        atomic_scaled = {
            action: pipeline_scaled_predictions(action, feats, ai, st, stop)
            for action in ATOMIC_ACTIONS
        }
        target = feats["target"][st:stop, ai]
        rewards: dict[str, float] = {}
        for action in ATOMIC_ACTIONS:
            # Positive affine within-episode scaling does not change a single
            # pipeline's Spearman reward; scaled predictions are used so the
            # same causal arrays define both atomic and combination rewards.
            rewards[action] = spearman_ic(atomic_scaled[action], target)
        for combo, parts in COMBINATION_SPECS.items():
            pred = combination_predictions(parts, atomic_scaled)
            rewards[combo] = spearman_ic(pred, target)
        ctx_fields = {f"ctx{j+1}": float(ctx[j]) for j in range(6)}
        for action in ACTIONS:
            rows.append({
                "asset": symbol,
                "month": month,
                "action": action,
                "reward": rewards[action],
                **ctx_fields,
            })
    return rows


_WORK_PANEL: FMRBPanel | None = None
_WORK_FEATS: dict[str, np.ndarray] | None = None


def _init_asset_worker(panel: FMRBPanel, feats: dict[str, np.ndarray]) -> None:
    global _WORK_PANEL, _WORK_FEATS
    _WORK_PANEL, _WORK_FEATS = panel, feats


def _compute_asset_worker(symbol: str) -> list[dict]:
    assert _WORK_PANEL is not None and _WORK_FEATS is not None
    return compute_asset_rows(_WORK_PANEL, _WORK_FEATS, symbol)


def compute_outcome_matrix(panel: FMRBPanel, symbols: list[str], n_jobs: int = 1) -> pd.DataFrame:
    feats = compute_feature_matrices(panel)
    if n_jobs <= 1:
        all_rows = [row for sym in symbols for row in compute_asset_rows(panel, feats, sym)]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        if mp.get_start_method() == "fork":
            # Linux fast path: workers inherit the large read-only arrays without
            # pickling hundreds of megabytes into every process.
            global _WORK_PANEL, _WORK_FEATS
            _WORK_PANEL, _WORK_FEATS = panel, feats
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                pieces = list(pool.map(_compute_asset_worker, symbols, chunksize=1))
            _WORK_PANEL = _WORK_FEATS = None
        else:
            # Spawn (Windows/macOS default) cannot see parent globals. Initialize
            # them explicitly in each worker rather than crashing with None.
            with ProcessPoolExecutor(
                max_workers=n_jobs,
                initializer=_init_asset_worker,
                initargs=(panel, feats),
            ) as pool:
                pieces = list(pool.map(_compute_asset_worker, symbols, chunksize=1))
        all_rows = [row for piece in pieces for row in piece]
    return pd.DataFrame(all_rows)


@dataclass
class ContextActionModel:
    coef: np.ndarray
    intercept: float
    mean: np.ndarray
    scale: np.ndarray
    nobs: int

    def predict_raw(self, x: np.ndarray) -> float:
        z = (x - self.mean) / self.scale
        z = np.clip(z, -3.0, 3.0)
        return float(self.intercept + z @ self.coef)


def fit_context_action_model(
    rows: pd.DataFrame,
    action: str,
    scaler_rows: pd.DataFrame | None = None,
) -> ContextActionModel:
    sub = rows[rows.action == action]
    cols = [f"ctx{j}" for j in range(1, 7)]
    X = sub[cols].to_numpy(dtype=float)
    y = sub.reward.to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    sub = sub.loc[ok].copy()
    X, y = X[ok], y[ok]
    if len(y) == 0:
        return ContextActionModel(np.zeros(6), 0.0, np.zeros(6), np.ones(6), 0)
    intercept = float(np.mean(y))
    if len(y) < MIN_CONTEXT_OBS:
        return ContextActionModel(np.zeros(6), intercept, np.zeros(6), np.ones(6), len(y))
    # Feature scaling is anchored to the development programs. Validation
    # outcomes may enter the regression memory after completion, but validation
    # contexts must not move the coordinate system itself.
    scaler_source = scaler_rows if scaler_rows is not None else rows
    scaler_sub = scaler_source[scaler_source.action == action]
    scaler_X = scaler_sub[cols].to_numpy(dtype=float)
    scaler_reward = scaler_sub.reward.to_numpy(dtype=float)
    scaler_ok = np.isfinite(scaler_X).all(axis=1) & np.isfinite(scaler_reward)
    scaler_mask = scaler_sub.asset.isin(DEVELOPMENT_ASSETS).to_numpy() & scaler_ok
    if scaler_mask.sum() >= 2:
        mean = scaler_X[scaler_mask].mean(axis=0)
        scale = scaler_X[scaler_mask].std(axis=0) + 1e-8
    else:
        mean = np.zeros(6)
        scale = np.ones(6)
    Z = np.clip((X - mean) / scale, -3.0, 3.0)
    model = Ridge(alpha=CONTEXT_RIDGE_ALPHA, fit_intercept=True)
    model.fit(Z, y)
    # Preserve the empirical mean exactly enough for residual shrinkage while
    # letting sklearn keep its intercept unpenalized.
    return ContextActionModel(model.coef_.astype(float), float(model.intercept_), mean, scale, len(y))


def permuted_context_rows(memory: pd.DataFrame, placebo_seed: int) -> pd.DataFrame:
    fit_rows = memory.copy()
    if len(fit_rows):
        cols = [f"ctx{j}" for j in range(1, 7)]
        rng = np.random.default_rng(placebo_seed)
        perm = rng.permutation(len(fit_rows))
        fit_rows.loc[:, cols] = fit_rows[cols].to_numpy()[perm]
    return fit_rows


def fit_context_models(memory: pd.DataFrame, placebo: bool = False, placebo_seed: int = 0,
                       actions: list[str] | None = None) -> dict[str, ContextActionModel]:
    fit_rows = permuted_context_rows(memory, placebo_seed) if placebo else memory
    # In the placebo world rewards are deliberately paired with shuffled
    # contexts, but validation contexts still must not alter the coordinate
    # system. Scaling therefore uses the original development contexts even
    # when the regression rows are permuted.
    scaler_rows = memory if placebo else None
    action_list = list(ACTIONS if actions is None else actions)
    return {a: fit_context_action_model(fit_rows, a, scaler_rows=scaler_rows) for a in action_list}


def empirical_bayes_asset_adjustments(sub: pd.DataFrame, model: ContextActionModel,
                                      assets: list[str]) -> np.ndarray:
    """Posterior asset-residual adjustments under a one-way random-effects approximation."""
    cols = [f"ctx{j}" for j in range(1, 7)]
    if not len(sub):
        return np.zeros(len(assets))
    Xmem = sub[cols].to_numpy(dtype=float)
    pred = np.array([model.predict_raw(x) for x in Xmem])
    sub = sub.assign(_resid=sub.reward.to_numpy(dtype=float) - pred)
    sub = sub[np.isfinite(sub._resid)]
    if not len(sub):
        return np.zeros(len(assets))
    grouped = sub.groupby("asset")._resid
    stats = grouped.agg(["mean", "count", "var"])
    stats["ss"] = (stats["count"] - 1).clip(lower=0) * stats["var"].fillna(0.0)
    noise_rows = stats[stats["count"] >= 2]
    if not len(noise_rows) or float((noise_rows["count"] - 1).sum()) <= 0:
        return np.zeros(len(assets))
    sigma2 = float(noise_rows["ss"].sum() / (noise_rows["count"] - 1).sum())
    if not np.isfinite(sigma2) or sigma2 <= 0 or len(stats) < 2:
        return np.zeros(len(assets))

    n = stats["count"].to_numpy(dtype=float)
    means = stats["mean"].to_numpy(dtype=float)
    total = float(n.sum())
    grand = float((n * means).sum() / total)
    groups = len(stats)
    denom_n0 = total - float((n * n).sum() / total)
    if groups <= 1 or denom_n0 <= 0:
        return np.zeros(len(assets))
    n0 = denom_n0 / (groups - 1)
    msb = float((n * (means - grand) ** 2).sum() / (groups - 1))
    tau2 = max(0.0, (msb - sigma2) / n0) if n0 > 0 else 0.0
    if not np.isfinite(tau2) or tau2 <= 0:
        return np.zeros(len(assets))

    mean_map = stats["mean"].to_dict()
    count_map = stats["count"].to_dict()
    adjustments = []
    for asset in assets:
        ni = float(count_map.get(asset, 0.0))
        mi = float(mean_map.get(asset, 0.0))
        reliability = (ni * tau2) / (ni * tau2 + sigma2) if ni > 0 else 0.0
        adjustments.append(reliability * mi)
    return np.array(adjustments, dtype=float)


def context_scores(memory: pd.DataFrame, contexts: pd.DataFrame, placebo: bool = False,
                   placebo_seed: int = 0, use_asset_residual: bool | str = True,
                   actions: list[str] | None = None) -> dict[str, np.ndarray]:
    # Residual diagnostics must use exactly the same context rows used to fit
    # the model. In particular, the placebo cannot unshuffle contexts when
    # computing residuals, or semantic information leaks back into the control.
    fit_memory = permuted_context_rows(memory, placebo_seed) if placebo else memory
    action_list = list(ACTIONS if actions is None else actions)
    models = fit_context_models(memory, placebo=placebo, placebo_seed=placebo_seed, actions=action_list)
    cols = [f"ctx{j}" for j in range(1, 7)]
    out: dict[str, np.ndarray] = {}
    assets = list(contexts.asset)
    Xall = contexts[cols].to_numpy(dtype=float)
    for action, model in models.items():
        sub = fit_memory[fit_memory.action == action].copy()
        base = np.array([model.predict_raw(x) for x in Xall], dtype=float)
        if use_asset_residual and len(sub):
            if use_asset_residual == "eb":
                adjustments = empirical_bayes_asset_adjustments(sub, model, assets)
            else:
                Xmem = sub[cols].to_numpy(dtype=float)
                pred = np.array([model.predict_raw(x) for x in Xmem])
                sub = sub.assign(_resid=sub.reward.to_numpy(dtype=float) - pred)
                sums = sub.groupby("asset")._resid.sum()
                counts = sub.groupby("asset")._resid.count()
                adjustments = np.array([
                    sums.get(a, 0.0) / (counts.get(a, 0) + ASSET_RESIDUAL_SHRINKAGE)
                    for a in assets
                ])
            base = base + adjustments
        out[action] = base
    return out


def deterministic_choice(scores: dict[str, np.ndarray], rng: np.random.Generator,
                         actions: list[str] | None = None) -> list[str]:
    action_list = list(ACTIONS if actions is None else actions)
    mat = np.stack([scores[a] for a in action_list], axis=1)
    choices: list[str] = []
    for row in mat:
        best = np.max(row)
        tied = np.flatnonzero(np.isclose(row, best, rtol=0, atol=1e-14))
        choices.append(action_list[int(tied[rng.integers(len(tied))])] if len(tied) > 1 else action_list[int(tied[0])])
    return choices


def _within_scores(memory: pd.DataFrame, assets: list[str], actions: list[str], recent: bool) -> dict[str, np.ndarray]:
    scores: dict[str, np.ndarray] = {}
    for action in actions:
        vals = []
        for asset in assets:
            hist = memory[(memory.asset == asset) & (memory.action == action)].sort_values("month")
            arr = hist.reward.to_numpy(dtype=float)
            if not recent:
                vals.append(np.nanmean(arr) if np.isfinite(arr).any() else 0.0)
                continue
            recent_arr = arr[-6:]
            recent_arr = recent_arr[np.isfinite(recent_arr)]
            finite = arr[np.isfinite(arr)]
            if len(recent_arr) >= 3:
                vals.append(np.mean(recent_arr))
            elif len(finite):
                vals.append(np.mean(finite))
            else:
                vals.append(0.0)
        scores[action] = np.array(vals)
    return scores


def simulate_policies(rows: pd.DataFrame, validation_assets: list[str], root: bytes) -> pd.DataFrame:
    seed = int.from_bytes(sha256(root + b"policy").digest()[:8], "big")
    rng = np.random.default_rng(seed)
    rows = rows.copy()
    rows["month"] = rows.month.astype(str)
    val_months = [str(x) for x in VALIDATION_MONTHS]
    output: list[dict] = []

    pretrain = rows[(rows.asset.isin(DEVELOPMENT_ASSETS)) & (rows.month < "2024-01")]
    means = pretrain.groupby("action").reward.mean()
    means = means.reindex(ACTIONS).dropna()
    fixed_best = str(means.idxmax()) if len(means) else "simple_rev18"
    static_memory = pretrain

    unknown = [asset for asset in validation_assets if asset not in VALIDATION_ENTRY_MONTHS and asset not in DEVELOPMENT_ASSETS]
    if unknown:
        raise ValueError(f"validation assets lack frozen entry months: {unknown}")
    # Development assets may be used as mechanical pseudo-validation fixtures in
    # development-only integrity tests; real validation assets must be frozen.
    entry_by_asset = {asset: VALIDATION_ENTRY_MONTHS.get(asset, "2024-01") for asset in validation_assets}
    for month in val_months:
        before = rows.month < month
        entry_series = rows.asset.map(VALIDATION_ENTRY_MONTHS).fillna("2024-01")
        covered = rows.asset.isin(DEVELOPMENT_ASSETS) | (rows.month >= entry_series)
        memory = rows[before & covered]
        eligible_assets = [asset for asset in validation_assets if entry_by_asset.get(asset, "2024-01") <= month]
        current = rows[(rows.month == month) & (rows.asset.isin(eligible_assets))]
        if not len(current):
            continue
        wide = current.pivot_table(index="asset", columns="action", values="reward", aggfunc="first")
        wide = wide.reindex(columns=ACTIONS)
        ctx = current.drop_duplicates("asset").set_index("asset").loc[wide.index].reset_index()
        assets = list(wide.index)
        n = len(assets)

        policy_choices: dict[str, list[str]] = {}
        policy_choices["fixed_rev18"] = ["simple_rev18"] * n
        policy_choices["fixed_combo3"] = [PRIMARY_COMBO_ACTION] * n
        policy_choices["fixed_combo_all"] = ["zmean_all"] * n
        policy_choices["fixed_best_train"] = [fixed_best] * n
        uniform_idx = rng.integers(0, len(ACTIONS), size=n)
        policy_choices["uniform"] = [ACTIONS[int(i)] for i in uniform_idx]

        within_scores = _within_scores(memory, assets, ACTIONS, recent=False)
        recent_scores = _within_scores(memory, assets, ACTIONS, recent=True)
        recent_scores_atomic = _within_scores(memory, assets, ATOMIC_ACTIONS, recent=True)
        policy_choices["within_mean"] = deterministic_choice(within_scores, rng, ACTIONS)
        policy_choices["within_recent6"] = deterministic_choice(recent_scores, rng, ACTIONS)
        policy_choices["within_recent6_atomic"] = deterministic_choice(recent_scores_atomic, rng, ATOMIC_ACTIONS)

        stat_scores = context_scores(static_memory, ctx, use_asset_residual=False, actions=ACTIONS)
        policy_choices["static_contextual"] = deterministic_choice(stat_scores, rng, ACTIONS)

        placebo_seed = int.from_bytes(sha256(root + b"placebo" + month.encode()).digest()[:8], "big")
        placebo_hard_scores = context_scores(memory, ctx, placebo=True, placebo_seed=placebo_seed, actions=ACTIONS)
        policy_choices["placebo_hard"] = deterministic_choice(placebo_hard_scores, rng, ACTIONS)
        placebo_eb_scores = context_scores(
            memory, ctx, placebo=True, placebo_seed=placebo_seed,
            use_asset_residual="eb", actions=ACTIONS,
        )
        policy_choices["placebo_eb"] = deterministic_choice(placebo_eb_scores, rng, ACTIONS)

        hard_scores = context_scores(memory, ctx, actions=ACTIONS)
        policy_choices["transfer_hard"] = deterministic_choice(hard_scores, rng, ACTIONS)
        eb_scores = context_scores(memory, ctx, use_asset_residual="eb", actions=ACTIONS)
        policy_choices["transfer_eb"] = deterministic_choice(eb_scores, rng, ACTIONS)
        hard_atomic_scores = context_scores(memory, ctx, actions=ATOMIC_ACTIONS)
        policy_choices["transfer_hard_atomic"] = deterministic_choice(hard_atomic_scores, rng, ATOMIC_ACTIONS)
        eb_atomic_scores = context_scores(memory, ctx, use_asset_residual="eb", actions=ATOMIC_ACTIONS)
        policy_choices["transfer_eb_atomic"] = deterministic_choice(eb_atomic_scores, rng, ATOMIC_ACTIONS)

        for k, asset in enumerate(assets):
            for policy, choices in policy_choices.items():
                action = choices[k]
                output.append({
                    "asset": asset,
                    "month": month,
                    "policy": policy,
                    "action": action,
                    "reward": float(wide.loc[asset, action]),
                })
    return pd.DataFrame(output)


def oracle_diagnostics(rows: pd.DataFrame, validation_assets: list[str]) -> dict:
    """Noncausal oracle diagnostics; never exposed to non-oracle controllers."""
    months = {str(x) for x in VALIDATION_MONTHS}
    sub = rows[(rows.asset.isin(validation_assets)) & (rows.month.astype(str).isin(months))].copy()
    wide = sub.pivot_table(index=["asset", "month"], columns="action", values="reward", aggfunc="first")
    wide = wide.reindex(columns=ACTIONS)
    episode_oracle = wide.max(axis=1, skipna=True)
    action_means = wide.mean(axis=0, skipna=True)
    episode_selections = []
    for (asset, month), row in wide.iterrows():
        valid = row.dropna()
        if len(valid):
            best_reward = float(valid.max())
            best_action = str(valid.index[valid.to_numpy(dtype=float) == best_reward][0])
        else:
            best_reward = None
            best_action = None
        episode_selections.append({
            "asset": str(asset),
            "month": str(month),
            "oracle_action": best_action,
            "oracle_reward": best_reward,
        })
    return {
        "episode_oracle_mean": float(episode_oracle.mean()),
        "uniform_expectation": float(wide.mean(axis=1, skipna=True).mean()),
        "action_means": {str(k): float(v) for k, v in action_means.items()},
        "best_fixed_action": str(action_means.idxmax()) if len(action_means) else None,
        "best_fixed_mean": float(action_means.max()) if len(action_means) else float("nan"),
        "episode_selections": episode_selections,
    }

def root_commitment(root: bytes) -> str:
    return sha256(root).hexdigest()


def paired_frame(policy_rows: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    pa = policy_rows[policy_rows.policy == a][["asset", "month", "reward"]].rename(columns={"reward": "a"})
    pb = policy_rows[policy_rows.policy == b][["asset", "month", "reward"]].rename(columns={"reward": "b"})
    merged = pa.merge(pb, on=["asset", "month"])
    merged["diff"] = merged.a - merged.b
    return merged.dropna(subset=["diff"])


def _mean_diff(df: pd.DataFrame) -> float:
    return float(df["diff"].mean()) if len(df) else float("nan")


def bootstrap_contrast(diff: pd.DataFrame, root: bytes, name: str, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    seed = int.from_bytes(sha256(root + b"boot" + name.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    assets = np.array(sorted(diff.asset.unique()))
    months = np.array(sorted(diff.month.unique()))
    wide = diff.pivot_table(index="asset", columns="month", values="diff", aggfunc="first")
    arr = wide.reindex(index=assets, columns=months).to_numpy(dtype=float)

    # Vectorized asset-cluster bootstrap. Repeated assets are duplicated by
    # integer indexing, exactly as required for sampling with replacement.
    asset_ids = rng.integers(0, len(assets), size=(replicates, len(assets)))
    asset_draws = np.take(arr, asset_ids.ravel(), axis=0).reshape(replicates, len(assets), arr.shape[1])
    asset_stats = np.nanmean(asset_draws, axis=(1, 2))

    # Non-overlapping contiguous 3-month blocks. Repeated blocks are duplicated
    # by integer indexing rather than collapsed by an isin membership test. A
    # final partial calendar block is padded with NaNs so 35-month validation
    # spans neither discard nor invent episode evidence.
    block_month_ids = [np.arange(i, min(i + 3, len(months))) for i in range(0, len(months), 3)]
    max_len = max(len(x) for x in block_month_ids)
    nblocks = len(block_month_ids)
    block_index = np.full((nblocks, max_len), -1, dtype=int)
    for bi, ids in enumerate(block_month_ids):
        block_index[bi, :len(ids)] = ids
    block_ids = rng.integers(0, nblocks, size=(replicates, nblocks))
    chosen_month_ids = block_index[block_ids].reshape(replicates, -1)
    month_draws = np.full((arr.shape[0], replicates, chosen_month_ids.shape[1]), np.nan)
    for col in range(chosen_month_ids.shape[1]):
        ids = chosen_month_ids[:, col]
        valid = ids >= 0
        month_draws[:, valid, col] = arr[:, ids[valid]]
    month_stats = np.nanmean(month_draws, axis=(0, 2))

    # Joint two-way resampling is required because finance panels can be
    # dependent across both assets and time. Resampling only one dimension can
    # materially understate the uncertainty of the paired mean. Repeated assets
    # and repeated contiguous month blocks are both duplicated. Invalid padded
    # positions in the final partial block remain NaN and are not counted.
    safe_month_ids = np.maximum(chosen_month_ids, 0)
    joint_draws = np.take_along_axis(
        asset_draws,
        safe_month_ids[:, None, :],
        axis=2,
    )
    joint_draws = np.where(chosen_month_ids[:, None, :] >= 0, joint_draws, np.nan)
    joint_stats = np.nanmean(joint_draws, axis=(1, 2))

    def interval(vals):
        arrv = np.asarray(vals, dtype=float)
        return float(np.quantile(arrv, 0.025)), float(np.quantile(arrv, 0.975))

    alo, ahi = interval(asset_stats)
    mlo, mhi = interval(month_stats)
    jlo, jhi = interval(joint_stats)
    return {
        "mean": _mean_diff(diff),
        "asset_interval": [alo, ahi],
        "month_block_interval": [mlo, mhi],
        "joint_asset_month_block_interval": [jlo, jhi],
        "conservative_interval": [min(alo, mlo, jlo), max(ahi, mhi, jhi)],
        "n": int(len(diff)),
    }


def _positive_axis(interval: list[float], margin: float | None = None) -> str:
    if margin is not None and interval[0] > margin:
        return "PASS"
    if margin is None and interval[0] > 0:
        return "PASS"
    if interval[1] < 0:
        return "FAIL-HARM" if margin is not None else "FAIL"
    if margin is not None and interval[1] < margin:
        return "FAIL-PRACTICAL"
    return "INCONCLUSIVE"


def evaluate_policies(policy_rows: pd.DataFrame, root: bytes, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    contrasts = {
        "C1_combo3_minus_fixed_rev18": ("fixed_combo3", "fixed_rev18"),
        "C2_hard_atomic_minus_fixed_rev18": ("transfer_hard_atomic", "fixed_rev18"),
        "C3_eb_minus_hard_fullmenu": ("transfer_eb", "transfer_hard"),
        "C4_eb_minus_within_recent6": ("transfer_eb", "within_recent6"),
        "C5_eb_minus_static_contextual": ("transfer_eb", "static_contextual"),
        "C6_eb_minus_placebo_eb": ("transfer_eb", "placebo_eb"),
        "C7_eb_minus_fixed_combo3": ("transfer_eb", "fixed_combo3"),
        "C8_hard_fullmenu_minus_fixed_combo3": ("transfer_hard", "fixed_combo3"),
    }
    out = {}
    for name, (a, b) in contrasts.items():
        diff = paired_frame(policy_rows, a, b)
        out[name] = bootstrap_contrast(diff, root, name, replicates=replicates)

    c1 = out["C1_combo3_minus_fixed_rev18"]["conservative_interval"]
    c3 = out["C3_eb_minus_hard_fullmenu"]["conservative_interval"]
    c4 = out["C4_eb_minus_within_recent6"]["conservative_interval"]
    c6 = out["C6_eb_minus_placebo_eb"]["conservative_interval"]
    c7 = out["C7_eb_minus_fixed_combo3"]["conservative_interval"]

    axes = {
        "combination_replication": _positive_axis(c1, MARGIN),
        "empirical_bayes_increment": _positive_axis(c3),
        "semantic_evidence": _positive_axis(c6),
        "continual_memory_evidence": _positive_axis(c4),
    }
    if c7[0] > MARGIN and c6[0] > 0 and c4[0] > 0:
        decision = "PASS-ADAPTIVE-BEYOND-COMBINATION"
    elif c7[1] < 0 or c4[1] < 0:
        decision = "FAIL-HARM"
    elif c7[1] < MARGIN:
        decision = "FAIL-PRACTICAL"
    elif c1[0] > MARGIN:
        decision = "PASS-COMBINATION-BASELINE"
    else:
        decision = "INCONCLUSIVE"
    return {"contrasts": out, "decision_axes": axes, "decision": decision, "margin": MARGIN}


def sha256_file(path: Path) -> str:
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    # Evidence hashes are defined over LF bytes on every operating system.
    # newline="" disables platform text-mode CRLF translation on Windows.
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)
