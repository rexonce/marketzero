"""FMRB-2 power-aware financial meta-research benchmark implementation.

Implements the frozen `FMRB2-CAX-POWER-v1.1` protocol: causal monthly
prediction pipelines, complete ex-post feedback, contextual cross-asset
transfer controls, and dependence-aware paired inference.  This module is a
predictive research benchmark only; it has no trading or execution semantics.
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

PROTOCOL_VERSION = "FMRB2-CAX-POWER-v1.1"
TRAIN_BARS = 2160
CONTEXT_BARS = 1080
REGIME_BARS = 180
RIDGE_ALPHA = 10.0
CONTEXT_RIDGE_ALPHA = 25.0
MIN_CONTEXT_OBS = 24
ASSET_RESIDUAL_SHRINKAGE = 6.0
MARGIN = 0.005
BOOTSTRAP_REPLICATES = 10_000

DEVELOPMENT_ASSETS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT",
    "DOGEUSDT", "TRXUSDT", "LINKUSDT", "LTCUSDT", "ATOMUSDT", "ETCUSDT",
    "XLMUSDT", "NEOUSDT", "AVAXUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT",
]

VALIDATION_CANDIDATES = [
    "1INCHUSDT", "AGLDUSDT", "ALICEUSDT", "AMPUSDT", "ANKRUSDT", "ARPAUSDT",
    "ARUSDT", "AUCTIONUSDT", "AUDIOUSDT", "BANDUSDT", "BELUSDT", "BICOUSDT",
    "BNTUSDT", "C98USDT", "CAKEUSDT", "CELRUSDT", "CFXUSDT", "CHRUSDT",
    "CKBUSDT", "COTIUSDT", "CTKUSDT", "CTSIUSDT", "CVXUSDT", "DODOUSDT",
    "DUSKUSDT", "EGLDUSDT", "FIDAUSDT", "FLUXUSDT", "GTCUSDT", "HOTUSDT",
    "ILVUSDT", "IOSTUSDT", "IOTXUSDT", "JASMYUSDT", "JOEUSDT", "JSTUSDT",
    "KNCUSDT", "LPTUSDT", "MASKUSDT", "MBLUSDT", "MINAUSDT", "MOVRUSDT",
    "MTLUSDT", "NMRUSDT", "OGNUSDT", "OGUSDT", "ONEUSDT", "ONGUSDT",
    "ONTUSDT", "PEOPLEUSDT", "PHAUSDT", "POWRUSDT", "QNTUSDT", "RADUSDT",
    "RAYUSDT", "RIFUSDT", "RLCUSDT", "ROSEUSDT", "RSRUSDT", "RUNEUSDT",
    "RVNUSDT", "SANTOSUSDT", "SFPUSDT", "SHIBUSDT", "SKLUSDT", "SLPUSDT",
    "SPELLUSDT", "STXUSDT", "SUSHIUSDT", "TLMUSDT", "TRBUSDT", "TWTUSDT",
    "UMAUSDT", "WAXPUSDT", "XECUSDT", "XVGUSDT", "XVSUSDT", "YGGUSDT",
    "ZENUSDT", "ZILUSDT",
]
ACTIONS = [
    "simple_rev18",
    "simple_closepos",
    "meanrev_ridge",
    "micro_ridge",
    "marketrel_ridge",
    "all_ridge",
]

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


def audit_candidate_quality(df: pd.DataFrame) -> tuple[bool, list[str], dict]:
    # Raw files use Binance open-time stamps, while the deterministic quality
    # grid and scored episodes are defined in completed-bar close time.
    df = df.copy()
    df.index = df.index + pd.Timedelta(hours=4)
    reasons: list[str] = []
    qs = pd.Timestamp(QUALITY_START)
    qe = pd.Timestamp(QUALITY_END)
    sub = df[(df.index >= qs) & (df.index < qe)]
    expected = len(pd.date_range(qs, qe, freq="4h", inclusive="left"))
    coverage = len(sub) / expected if expected else 0.0
    if coverage < 0.98:
        reasons.append(f"coverage {coverage:.5f} below 0.98")
    if len(sub) < expected * 0.5:
        max_gap = expected
    else:
        present = pd.date_range(qs, qe, freq="4h", inclusive="left").isin(sub.index)
        max_gap = run = 0
        for ok in present:
            run = 0 if ok else run + 1
            max_gap = max(max_gap, run)
    if max_gap > 12:
        reasons.append(f"gap {max_gap} bars exceeds 12")
    if len(sub) and not (sub[["open", "high", "low", "close"]] > 0).all().all():
        reasons.append("nonpositive OHLC")
    if len(sub) and (sub["volume"] < 0).any():
        reasons.append("negative volume")
    episode_min = 1.0
    for per in VALIDATION_MONTHS:
        st = per.start_time
        en = (per + 1).start_time
        exp = len(pd.date_range(st, en, freq="4h", inclusive="left"))
        got = len(df[(df.index >= st) & (df.index < en)])
        episode_min = min(episode_min, got / exp if exp else 0.0)
    if episode_min < 0.90:
        reasons.append(f"episode coverage {episode_min:.5f} below 0.90")
    stats = {"coverage": coverage, "max_gap_bars": int(max_gap), "min_episode_coverage": episode_min, "rows": int(len(sub))}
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


def _fit_ridge_predict(feats: dict[str, np.ndarray], names: list[str], ai: int,
                       train_pos: np.ndarray, pred_pos: np.ndarray) -> np.ndarray:
    xtr = np.stack([feats[n][train_pos, ai] for n in names], axis=1)
    ytr = feats["target"][train_pos, ai]
    ok = np.isfinite(xtr).all(axis=1) & np.isfinite(ytr)
    xtr, ytr = xtr[ok], ytr[ok]
    xp = np.stack([feats[n][pred_pos, ai] for n in names], axis=1)
    pred = np.full(len(pred_pos), np.nan)
    okp = np.isfinite(xp).all(axis=1)
    if len(ytr) < 500 or not okp.any():
        return pred
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0) + 1e-8
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    model.fit((xtr - mu) / sd, ytr)
    pred[okp] = model.predict((xp[okp] - mu) / sd)
    return pred


def pipeline_predictions(action: str, feats: dict[str, np.ndarray], ai: int,
                         start: int, stop_exclusive: int) -> np.ndarray:
    pred_pos = np.arange(start, stop_exclusive)
    if action == "simple_rev18":
        return -feats["ret18"][pred_pos, ai]
    if action == "simple_closepos":
        return -feats["close_pos"][pred_pos, ai]
    train_pos = np.arange(start - TRAIN_BARS - 1, start - 1)
    if train_pos[0] < 0:
        return np.full(len(pred_pos), np.nan)
    return _fit_ridge_predict(feats, FEATURE_GROUPS[action], ai, train_pos, pred_pos)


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
    months = TRAIN_MONTHS if symbol in DEVELOPMENT_ASSETS else VALIDATION_MONTHS
    positions = month_positions(panel.dates, months)
    rows: list[dict] = []
    for month, (st, en) in positions.items():
        # Prediction timestamps end one bar before the month boundary so each
        # target close is fully inside the completed episode.
        stop = en - 1
        ctx = context_vector(panel, feats, ai, st)
        for action in ACTIONS:
            pred = pipeline_predictions(action, feats, ai, st, stop)
            target = feats["target"][st:stop, ai]
            reward = spearman_ic(pred, target)
            rows.append({
                "asset": symbol,
                "month": month,
                "action": action,
                "reward": reward,
                **{f"ctx{j+1}": float(ctx[j]) for j in range(6)},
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


def fit_context_models(memory: pd.DataFrame, placebo: bool = False, placebo_seed: int = 0) -> dict[str, ContextActionModel]:
    fit_rows = permuted_context_rows(memory, placebo_seed) if placebo else memory
    # In the placebo world rewards are deliberately paired with shuffled
    # contexts, but validation contexts still must not alter the coordinate
    # system. Scaling therefore uses the original development contexts even
    # when the regression rows are permuted.
    scaler_rows = memory if placebo else None
    return {a: fit_context_action_model(fit_rows, a, scaler_rows=scaler_rows) for a in ACTIONS}


def context_scores(memory: pd.DataFrame, contexts: pd.DataFrame, placebo: bool = False,
                   placebo_seed: int = 0, use_asset_residual: bool = True) -> dict[str, np.ndarray]:
    # Residual diagnostics must use exactly the same context rows used to fit
    # the model. In particular, the placebo cannot unshuffle contexts when
    # computing residuals, or semantic information leaks back into the control.
    fit_memory = permuted_context_rows(memory, placebo_seed) if placebo else memory
    models = fit_context_models(memory, placebo=placebo, placebo_seed=placebo_seed)
    cols = [f"ctx{j}" for j in range(1, 7)]
    out: dict[str, np.ndarray] = {}
    assets = contexts.asset.to_numpy()
    Xall = contexts[cols].to_numpy(dtype=float)
    for action, model in models.items():
        sub = fit_memory[fit_memory.action == action].copy()
        base = np.array([model.predict_raw(x) for x in Xall], dtype=float)
        if use_asset_residual and len(sub):
            cols = [f"ctx{j}" for j in range(1, 7)]
            Xmem = sub[cols].to_numpy(dtype=float)
            pred = np.array([model.predict_raw(x) for x in Xmem])
            sub = sub.assign(_resid=sub.reward.to_numpy(dtype=float) - pred)
            sums = sub.groupby("asset")._resid.sum()
            counts = sub.groupby("asset")._resid.count()
            adjustments = np.array([sums.get(a, 0.0) / (counts.get(a, 0) + ASSET_RESIDUAL_SHRINKAGE) for a in assets])
            base = base + adjustments
        out[action] = base
    return out


def deterministic_choice(scores: dict[str, np.ndarray], rng: np.random.Generator) -> list[str]:
    mat = np.stack([scores[a] for a in ACTIONS], axis=1)
    choices: list[str] = []
    for row in mat:
        best = np.max(row)
        tied = np.flatnonzero(np.isclose(row, best, rtol=0, atol=1e-14))
        choices.append(ACTIONS[int(tied[rng.integers(len(tied))])] if len(tied) > 1 else ACTIONS[int(tied[0])])
    return choices


def simulate_policies(rows: pd.DataFrame, validation_assets: list[str], root: bytes) -> pd.DataFrame:
    seed = int.from_bytes(sha256(root + b"policy").digest()[:8], "big")
    rng = np.random.default_rng(seed)
    rows = rows.copy()
    rows["month"] = rows.month.astype(str)
    val_months = [str(x) for x in VALIDATION_MONTHS]
    output: list[dict] = []

    pretrain = rows[(rows.asset.isin(DEVELOPMENT_ASSETS)) & (rows.month < "2024-01")]
    means = pretrain.groupby("action").reward.mean()
    fixed_best = means.idxmax() if len(means) else "simple_rev18"

    static_memory = pretrain
    for month in val_months:
        # Validation assets enter research coverage at 2024-01. Their raw price
        # history may train pipelines, but their experiment outcomes before
        # coverage are excluded; otherwise the holdout would be meaningless.
        before = rows.month < month
        covered = rows.asset.isin(DEVELOPMENT_ASSETS) | (rows.month >= "2024-01")
        memory = rows[before & covered]
        current = rows[(rows.month == month) & (rows.asset.isin(validation_assets))]
        if not len(current):
            continue
        wide = current.pivot_table(index="asset", columns="action", values="reward", aggfunc="first")
        wide = wide.reindex(columns=ACTIONS)
        ctx = current.drop_duplicates("asset").set_index("asset").loc[wide.index].reset_index()
        assets = list(wide.index)
        n = len(assets)

        policy_choices: dict[str, list[str]] = {}
        policy_choices["fixed_rev18"] = ["simple_rev18"] * n
        policy_choices["fixed_best_train"] = [fixed_best] * n
        uniform_idx = rng.integers(0, len(ACTIONS), size=n)
        policy_choices["uniform"] = [ACTIONS[int(i)] for i in uniform_idx]

        within_scores: dict[str, np.ndarray] = {}
        recent_scores: dict[str, np.ndarray] = {}
        for action in ACTIONS:
            vals = []
            rvals = []
            for asset in assets:
                hist = memory[(memory.asset == asset) & (memory.action == action)].sort_values("month")
                arr = hist.reward.to_numpy(dtype=float)
                vals.append(np.nanmean(arr) if np.isfinite(arr).any() else 0.0)
                recent = arr[-6:]
                recent = recent[np.isfinite(recent)]
                finite = arr[np.isfinite(arr)]
                if len(recent) >= 3:
                    rvals.append(np.mean(recent))
                elif len(finite):
                    rvals.append(np.mean(finite))
                else:
                    rvals.append(0.0)
            within_scores[action] = np.array(vals)
            recent_scores[action] = np.array(rvals)
        policy_choices["within_mean"] = deterministic_choice(within_scores, rng)
        policy_choices["within_recent6"] = deterministic_choice(recent_scores, rng)

        stat_scores = context_scores(static_memory, ctx, use_asset_residual=False)
        policy_choices["static_contextual"] = deterministic_choice(stat_scores, rng)

        placebo_seed = int.from_bytes(sha256(root + b"placebo" + month.encode()).digest()[:8], "big")
        placebo_scores = context_scores(memory, ctx, placebo=True, placebo_seed=placebo_seed)
        policy_choices["placebo_context"] = deterministic_choice(placebo_scores, rng)
        trans_scores = context_scores(memory, ctx)
        policy_choices["transfer_contextual"] = deterministic_choice(trans_scores, rng)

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


def evaluate_policies(policy_rows: pd.DataFrame, root: bytes, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    contrasts = {
        "C1_transfer_minus_fixed_rev18": ("transfer_contextual", "fixed_rev18"),
        "C2_transfer_minus_within_recent6": ("transfer_contextual", "within_recent6"),
        "C3_transfer_minus_static_contextual": ("transfer_contextual", "static_contextual"),
        "C4_transfer_minus_placebo": ("transfer_contextual", "placebo_context"),
    }
    out = {}
    for name, (a, b) in contrasts.items():
        diff = paired_frame(policy_rows, a, b)
        out[name] = bootstrap_contrast(diff, root, name, replicates=replicates)
    c1 = out["C1_transfer_minus_fixed_rev18"]["conservative_interval"]
    c2 = out["C2_transfer_minus_within_recent6"]["conservative_interval"]
    c3 = out["C3_transfer_minus_static_contextual"]["conservative_interval"]
    c4 = out["C4_transfer_minus_placebo"]["conservative_interval"]
    if c1[1] < 0 or c2[1] < 0:
        decision = "FAIL-HARM"
    elif c1[1] < MARGIN or c2[1] < MARGIN:
        decision = "FAIL-PRACTICAL"
    elif c1[0] > MARGIN and c2[0] > MARGIN and c4[0] > 0:
        decision = "PASS-CONTINUAL" if c3[0] > MARGIN else "PASS-TRANSFER"
    else:
        decision = "INCONCLUSIVE"
    return {"contrasts": out, "decision": decision, "margin": MARGIN}


def sha256_file(path: Path) -> str:
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)
