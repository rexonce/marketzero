"""FMRB-4 contrast-aware selective financial meta-research benchmark.

The module is strictly causal: features and contexts at time t use only data
available at or before close t, and episode rewards become controller memory
only after the episode completes. It contains no trading logic.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL_VERSION = "FMRB4-CONTRAST-SEL-v1.0"
MARGIN = 0.005
BOOTSTRAP_REPLICATES = 10_000
RIDGE_ALPHA = 25.0
Z_CRITICAL = 1.0
MIN_REWARD_OBS = 15
CONTEXT_MIN_OBS = 40
HARD_RESIDUAL_SHRINKAGE = 6.0
WITHIN_SHRINKAGE = 4.0

GRID_START = "2018-01-01"
GRID_END = "2026-12-01"  # exclusive; the last scored validation month is 2026-11
PRETRAIN_END = "2024-01"
MEMORY_START = "2019-01"
VALIDATION_START = "2024-01"
VALIDATION_END = "2026-11"
VALIDATION_MONTHS = [str(x) for x in pd.period_range(VALIDATION_START, VALIDATION_END, freq="M")]
# Protocol-deviation quarantine: during a pre-freeze interface smoke test,
# reward/policy rows for these eight episodes were accidentally computed and
# inspected before validation-root commitment. They are excluded from official
# evaluation. The exposure affected only these episodes, was not used to tune
# the action menu or decision rules, and is disclosed in the freeze amendment.
CONTAMINATED_VALIDATION_EPISODES = {
    (asset, month)
    for asset in ("A", "AAL", "ABNB", "ABT")
    for month in ("2024-01", "2024-02")
}
CONTEXT_COLUMNS = [f"ctx{i}" for i in range(1, 7)]

DEVELOPMENT_ASSETS = [
    "AAPL", "ABBV", "ADBE", "AMD", "AMZN", "AVGO", "BA", "BAC", "C", "CAT",
    "COP", "COST", "CRM", "CSCO", "CVX", "DE", "DIS", "GE", "GOOGL", "GS",
    "HD", "HON", "IBM", "INTC", "JPM", "KO", "LLY", "MA", "MCD", "META",
    "MRK", "MS", "MSFT", "NFLX", "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG",
    "QCOM", "SBUX", "SLB", "TGT", "TMO", "UNH", "V", "WFC", "WMT", "XOM",
]

LAMBDA_VALUES = {
    "lam0p0": 0.0,
    "lam0p25": 0.25,
    "lam0p5": 0.5,
    "lam0p75": 0.75,
    "lam1p0": 1.0,
    "lam1p25": 1.25,
}
BASELINE_ACTION = "lam1p0"
EXTRA_ACTIONS = ["rev5", "closepos_rev", "overnight_rev"]
ACTIONS = list(LAMBDA_VALUES) + EXTRA_ACTIONS
CANDIDATE_ACTIONS = [a for a in ACTIONS if a != BASELINE_ACTION]


def root_commitment(root: bytes) -> str:
    return sha256(root).hexdigest()


def root_action_order(actions: list[str], root: bytes, salt: bytes) -> list[str]:
    return sorted(actions, key=lambda a: sha256(root + b"tiebreak" + salt + a.encode()).digest())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)


@dataclass
class FMRB4Panel:
    symbols: list[str]
    validation_symbols: list[str]
    dates: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    validation_mask: np.ndarray
    raw_close: np.ndarray | None = None

    @property
    def asset_index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.symbols)}


def _read_daily_csv(path: Path) -> pd.DataFrame:
    if path.suffix == ".gz":
        df = pd.read_csv(path, compression="gzip")
    else:
        df = pd.read_csv(path)
    required = ["date", "open", "high", "low", "close", "volume"]
    if list(df.columns) != required:
        raise ValueError(f"{path}: expected columns {required}, got {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def load_panel(
    validation_data_dir: Path | str,
    development_data_dir: Path | str,
    validation_assets: list[str],
    development_assets: list[str] | None = None,
    raw_close_path: Path | str | None = None,
    start: str = GRID_START,
    end: str = GRID_END,
) -> FMRB4Panel:
    """Load validation gzip CSVs plus existing development CSVs on the SPY calendar."""
    development_assets = list(DEVELOPMENT_ASSETS if development_assets is None else development_assets)
    validation_data_dir = Path(validation_data_dir)
    development_data_dir = Path(development_data_dir)
    spy_path = development_data_dir / "spy_1d.csv"
    spy = _read_daily_csv(spy_path)
    dates = spy.index[(spy.index >= pd.Timestamp(start)) & (spy.index < pd.Timestamp(end))]
    symbols = list(validation_assets) + [a for a in development_assets if a not in validation_assets]
    frames: dict[str, pd.DataFrame] = {}
    raw_closes: pd.DataFrame | None = None
    if raw_close_path is not None:
        raw_closes = pd.read_csv(raw_close_path, compression="gzip")
        if raw_closes.columns[0] != "date":
            raise ValueError(f"{raw_close_path}: first column must be date")
        raw_closes["date"] = pd.to_datetime(raw_closes["date"])
        raw_closes = raw_closes.set_index("date").sort_index()
    for sym in validation_assets:
        path = validation_data_dir / f"{sym.lower().replace('-', '_')}_1d.csv.gz"
        if not path.exists():
            raise FileNotFoundError(path)
        frames[sym] = _read_daily_csv(path)
    for sym in development_assets:
        if sym in validation_assets:
            continue
        path = development_data_dir / f"{sym.lower().replace('-', '_')}_1d.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames[sym] = _read_daily_csv(path)

    T, N = len(dates), len(symbols)
    op = np.full((T, N), np.nan)
    hi = np.full((T, N), np.nan)
    lo = np.full((T, N), np.nan)
    cl = np.full((T, N), np.nan)
    vo = np.full((T, N), np.nan)
    rc = np.full((T, N), np.nan)
    for k, sym in enumerate(symbols):
        sub = frames[sym].reindex(dates)
        op[:, k] = sub["open"].to_numpy(float)
        hi[:, k] = sub["high"].to_numpy(float)
        lo[:, k] = sub["low"].to_numpy(float)
        cl[:, k] = sub["close"].to_numpy(float)
        vo[:, k] = sub["volume"].to_numpy(float)
        if raw_closes is not None:
            if sym not in raw_closes.columns:
                raise ValueError(f"raw close panel is missing symbol {sym}")
            rc[:, k] = raw_closes[sym].reindex(dates).to_numpy(float)
        else:
            rc[:, k] = cl[:, k]
    mask = np.array([sym in set(validation_assets) for sym in symbols], dtype=bool)
    return FMRB4Panel(symbols, list(validation_assets), dates, op, hi, lo, cl, vo, mask, raw_close=rc)


def _shift(a: np.ndarray, periods: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    if periods > 0:
        out[periods:] = a[:-periods]
    elif periods < 0:
        out[:periods] = a[-periods:]
    else:
        out[:] = a
    return out


def compute_feature_matrices(panel: FMRB4Panel) -> dict[str, np.ndarray]:
    cl, hi, lo, op, vo = panel.close, panel.high, panel.low, panel.open, panel.volume
    ret1 = np.log(cl / _shift(cl, 1))
    val_ret = ret1[:, panel.validation_mask]
    with np.errstate(invalid="ignore"):
        mkt = np.nanmean(val_ret, axis=1)
    feats: dict[str, np.ndarray] = {"ret1": ret1, "mktret": mkt.reshape(-1, 1)}

    fret = np.log(_shift(cl, -1) / cl)
    fmkt = _shift(mkt, -1)
    feats["target"] = fret - fmkt[:, None]
    feats["ret5"] = np.log(cl / _shift(cl, 5))
    feats["ret20"] = np.log(cl / _shift(cl, 20))
    feats["mkt20"] = pd.Series(mkt).rolling(20, min_periods=20).sum().to_numpy(float).reshape(-1, 1)

    rdf = pd.DataFrame(ret1)
    mser = pd.Series(mkt)
    mr = mser.rolling(60, min_periods=CONTEXT_MIN_OBS)
    mmean = mr.mean().to_numpy(float)
    mvar = mr.var().to_numpy(float)
    rmean = rdf.rolling(60, min_periods=CONTEXT_MIN_OBS).mean().to_numpy(float)
    rvar = rdf.rolling(60, min_periods=CONTEXT_MIN_OBS).var().to_numpy(float)
    cov = rdf.rolling(60, min_periods=CONTEXT_MIN_OBS).cov(mser).to_numpy(float)
    # Pair the market variance with each asset's valid observations. Using the
    # unmasked market variance would let pre-listing or missing-asset windows
    # distort beta/correlation even though those rows cannot enter covariance.
    mkt_mat = np.repeat(mkt[:, None], ret1.shape[1], axis=1)
    mkt_paired = np.where(np.isfinite(ret1), mkt_mat, np.nan)
    mpvar = pd.DataFrame(mkt_paired).rolling(60, min_periods=CONTEXT_MIN_OBS).var().to_numpy(float)
    beta = cov / (mpvar + 1e-12)
    corr = cov / (np.sqrt(rvar) * np.sqrt(mpvar) + 1e-12)
    feats["beta"] = beta
    feats["mktcorr"] = corr
    feats["volatility"] = np.sqrt(rvar)
    feats["mktvol"] = np.sqrt(mvar).reshape(-1, 1)

    # Rolling lag-one autocorrelation, column-aligned with the one-day lagged return.
    ac = rdf.rolling(59, min_periods=CONTEXT_MIN_OBS - 1).corr(rdf.shift(1)).to_numpy(float)
    feats["autocorr"] = ac

    # Dividend-unadjusted raw close is required for liquidity level context:
    # later dividend back-adjustments must not rewrite historically observable
    # dollar-volume levels. Adjusted closes remain in use for returns/signals.
    dv_price = panel.raw_close if panel.raw_close is not None else cl
    dvol = dv_price * vo
    feats["dollarvol_med"] = pd.DataFrame(dvol).rolling(60, min_periods=CONTEXT_MIN_OBS).median().to_numpy(float)

    rng = hi - lo
    closepos = (cl - lo) / np.where(np.abs(rng) > 1e-12, rng, np.nan)
    closepos = np.where(np.isfinite(closepos), closepos, 0.5)
    closepos = np.where(np.isfinite(cl) & np.isfinite(hi) & np.isfinite(lo), closepos, np.nan)
    feats["closepos"] = closepos
    feats["overnight"] = np.log(op / _shift(cl, 1))

    for action, lam in LAMBDA_VALUES.items():
        feats[action] = -(feats["ret20"] - lam * beta * feats["mkt20"])
    feats["rev5"] = -feats["ret5"]
    feats["closepos_rev"] = -closepos
    feats["overnight_rev"] = -feats["overnight"]
    return feats


def month_positions(dates: pd.DatetimeIndex, months: list[str]) -> dict[str, tuple[int, int]]:
    out = {}
    for ms in months:
        per = pd.Period(ms, freq="M")
        st = int(dates.searchsorted(per.start_time))
        en = int(dates.searchsorted((per + 1).start_time))
        if st < len(dates) and en > st:
            out[str(per)] = (st, en)
    return out


def spearman_ic(x: np.ndarray, y: np.ndarray, min_obs: int = MIN_REWARD_OBS) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_obs:
        return float("nan")
    xs = pd.Series(x[ok]).rank().to_numpy(float)
    ys = pd.Series(y[ok]).rank().to_numpy(float)
    if xs.std() == 0 or ys.std() == 0:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def context_vector(panel: FMRB4Panel, feats: dict[str, np.ndarray], ai: int, start: int) -> np.ndarray:
    pos = start - 1
    if pos < 0:
        return np.full(6, np.nan)
    dv = feats["dollarvol_med"][pos, ai]
    return np.array([
        np.log(max(dv, 1.0)) if np.isfinite(dv) else np.nan,
        feats["volatility"][pos, ai],
        feats["beta"][pos, ai],
        feats["mktcorr"][pos, ai],
        feats["autocorr"][pos, ai],
        feats["mktvol"][pos, 0],
    ], dtype=float)


def compute_asset_rows(panel: FMRB4Panel, feats: dict[str, np.ndarray], symbol: str, months: list[str]) -> list[dict]:
    ai = panel.asset_index[symbol]
    positions = month_positions(panel.dates, months)
    rows = []
    for month, (st, en) in positions.items():
        # The final trading timestamp is excluded so every next-day target close
        # is inside the completed episode.
        stop = en - 1
        idx = np.arange(st, stop)
        ctx = context_vector(panel, feats, ai, st)
        row = {"asset": symbol, "month": month}
        for action in ACTIONS:
            row[action] = spearman_ic(feats[action][idx, ai], feats["target"][idx, ai])
        for j, val in enumerate(ctx, 1):
            row[f"ctx{j}"] = float(val)
        rows.append(row)
    return rows


_WORK_PANEL: FMRB4Panel | None = None
_WORK_FEATS: dict[str, np.ndarray] | None = None
_WORK_MONTHS: list[str] | None = None


def _init_worker(panel: FMRB4Panel, feats: dict[str, np.ndarray], months: list[str]) -> None:
    global _WORK_PANEL, _WORK_FEATS, _WORK_MONTHS
    _WORK_PANEL, _WORK_FEATS, _WORK_MONTHS = panel, feats, months


def _compute_worker(symbol: str) -> list[dict]:
    assert _WORK_PANEL is not None and _WORK_FEATS is not None and _WORK_MONTHS is not None
    return compute_asset_rows(_WORK_PANEL, _WORK_FEATS, symbol, _WORK_MONTHS)


def compute_outcome_matrix(panel: FMRB4Panel, feats: dict[str, np.ndarray], symbols: list[str], months: list[str], n_jobs: int = 1) -> pd.DataFrame:
    if n_jobs <= 1:
        rows = [r for sym in symbols for r in compute_asset_rows(panel, feats, sym, months)]
    else:
        import multiprocessing as mp
        with mp.Pool(n_jobs, initializer=_init_worker, initargs=(panel, feats, months)) as pool:
            parts = pool.map(_compute_worker, symbols, chunksize=1)
        rows = [r for part in parts for r in part]
    return pd.DataFrame(rows)


@dataclass
class RidgeUncertaintyModel:
    coef: np.ndarray
    cov: np.ndarray
    sigma2: float
    nobs: int
    mean: np.ndarray
    scale: np.ndarray

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        z = np.clip((np.asarray(x, dtype=float) - self.mean) / self.scale, -3.0, 3.0)
        v = np.r_[1.0, z]
        return float(v @ self.coef), float(max(v @ self.cov @ v, 0.0))


def _design_matrix(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    Z = np.clip((X - mean) / scale, -3.0, 3.0)
    return np.column_stack([np.ones(len(Z)), Z])


def fit_ridge_uncertainty(X: np.ndarray, y: np.ndarray, mean: np.ndarray, scale: np.ndarray, alpha: float = RIDGE_ALPHA) -> RidgeUncertaintyModel:
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) == 0:
        return RidgeUncertaintyModel(np.zeros(7), np.eye(7) * 1e12, 1.0, 0, np.zeros(6), np.ones(6))
    Xa = _design_matrix(X, mean, scale)
    pen = np.eye(Xa.shape[1]) * alpha
    pen[0, 0] = 0.0
    XtX = Xa.T @ Xa
    A = XtX + pen
    Ainv = np.linalg.inv(A)
    coef = Ainv @ Xa.T @ y
    resid = y - Xa @ coef
    hat_trace = float(np.trace(Ainv @ XtX))
    df = max(1.0, len(y) - hat_trace)
    sigma2 = float((resid @ resid) / df)
    cov = sigma2 * (Ainv @ XtX @ Ainv)
    return RidgeUncertaintyModel(coef, cov, sigma2, len(y), mean, scale)


def eb_asset_stats(residuals: np.ndarray, assets: np.ndarray) -> tuple[dict[str, tuple[float, float]], float, float]:
    df = pd.DataFrame({"asset": assets, "r": residuals}).dropna()
    if not len(df):
        return {}, 0.0, 0.0
    stats = df.groupby("asset").r.agg(["mean", "count", "var"])
    stats["ss"] = (stats["count"] - 1).clip(lower=0) * stats["var"].fillna(0.0)
    noise_rows = stats[stats["count"] >= 2]
    if not len(noise_rows):
        return {}, 0.0, 0.0
    denom = float((noise_rows["count"] - 1).sum())
    if denom <= 0:
        return {}, 0.0, 0.0
    sigma2 = float(noise_rows["ss"].sum() / denom)
    n = stats["count"].to_numpy(float)
    means = stats["mean"].to_numpy(float)
    total = float(n.sum())
    grand = float((n * means).sum() / total)
    groups = len(stats)
    denom_n0 = total - float((n * n).sum() / total)
    if groups <= 1 or denom_n0 <= 0 or sigma2 <= 0:
        return {}, sigma2, 0.0
    n0 = denom_n0 / (groups - 1)
    msb = float((n * (means - grand) ** 2).sum() / (groups - 1))
    tau2 = max(0.0, (msb - sigma2) / n0)
    out = {}
    for asset, row in stats.iterrows():
        ni, mi = float(row["count"]), float(row["mean"])
        if tau2 > 0:
            reliability = (ni * tau2) / (ni * tau2 + sigma2)
            postvar = 1.0 / (ni / sigma2 + 1.0 / tau2)
        else:
            reliability, postvar = 0.0, 0.0
        out[str(asset)] = (reliability * mi, postvar)
    return out, sigma2, tau2


def hard_asset_adjustments(residuals: np.ndarray, assets: np.ndarray) -> dict[str, float]:
    df = pd.DataFrame({"asset": assets, "r": residuals}).dropna()
    if not len(df):
        return {}
    sums = df.groupby("asset").r.sum()
    counts = df.groupby("asset").r.count()
    return {str(a): float(sums.get(a, 0.0) / (counts.get(a, 0) + HARD_RESIDUAL_SHRINKAGE)) for a in counts.index}


def fit_feature_scaler(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pre = rows[rows.month.astype(str) < PRETRAIN_END]
    X = pre[CONTEXT_COLUMNS].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    if ok.sum() < 2:
        return np.zeros(6), np.ones(6)
    X = X[ok]
    return X.mean(axis=0), X.std(axis=0) + 1e-8


def build_contrast_long(rows: pd.DataFrame) -> pd.DataFrame:
    parts = []
    base = rows[BASELINE_ACTION].to_numpy(float)
    for action in CANDIDATE_ACTIONS:
        z = rows[["asset", "month"] + CONTEXT_COLUMNS].copy()
        z["action"] = action
        z["y"] = rows[action].to_numpy(float) - base
        parts.append(z)
    # Only reward availability is required here. Contextual regressions filter
    # non-finite context rows themselves, while context-free within-memory
    # controls must still see valid reward history.
    return pd.concat(parts, ignore_index=True).dropna(subset=["y"])


def build_absolute_long(rows: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for action in ACTIONS:
        z = rows[["asset", "month"] + CONTEXT_COLUMNS].copy()
        z["action"] = action
        z["y"] = rows[action].to_numpy(float)
        parts.append(z)
    return pd.concat(parts, ignore_index=True).dropna()


def permute_contexts_within_action(memory: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = memory.copy()
    rng = np.random.default_rng(seed)
    for action in out.action.unique():
        idx = np.where(out.action.to_numpy() == action)[0]
        if len(idx) > 1:
            original_positions = out.index[idx]
            vals = out.loc[original_positions, CONTEXT_COLUMNS].to_numpy()
            finite = np.isfinite(vals).all(axis=1)
            # Rows with incomplete contexts are ineligible for contextual
            # regression in both real and placebo memory. Permute only the
            # eligible rows so the placebo changes context assignment without
            # changing which rewards enter contextual training.
            if finite.sum() > 1:
                eligible_vals = vals[finite]
                permuted = vals.copy()
                permuted[finite] = eligible_vals[rng.permutation(len(eligible_vals))]
                out.loc[original_positions, CONTEXT_COLUMNS] = permuted
    return out


def _fit_action_scores(memory: pd.DataFrame, current: pd.DataFrame, scaler: tuple[np.ndarray, np.ndarray], actions: list[str]):
    mean_scale, scale_scale = scaler
    Xcur = current[CONTEXT_COLUMNS].to_numpy(float)
    cur_assets = current.asset.to_numpy()
    out = {}
    for action in actions:
        mem = memory[memory.action == action]
        Xmem = mem[CONTEXT_COLUMNS].to_numpy(float)
        ymem = mem.y.to_numpy(float)
        model = fit_ridge_uncertainty(Xmem, ymem, mean_scale, scale_scale)
        raw = np.zeros(len(current))
        var = np.full(len(current), 1e12)
        predmem = np.full(len(mem), np.nan)
        if len(mem):
            for k, x in enumerate(Xcur):
                raw[k], var[k] = model.predict(x)
            if len(Xmem):
                # Vectorized prediction for residual rows.
                Za = _design_matrix(Xmem, mean_scale, scale_scale)
                predmem = Za @ model.coef
        residuals = ymem - predmem
        eb, sigma2, tau2 = eb_asset_stats(residuals, mem.asset.to_numpy())
        hard = hard_asset_adjustments(residuals, mem.asset.to_numpy())
        eb_mean = raw.copy()
        eb_var = var.copy()
        hard_mean = raw.copy()
        for k, asset in enumerate(cur_assets):
            adj, postvar = eb.get(str(asset), (0.0, tau2))
            eb_mean[k] += adj
            eb_var[k] += postvar
            hard_mean[k] += hard.get(str(asset), 0.0)
        out[action] = {
            "raw": raw,
            "var": var,
            "eb_mean": eb_mean,
            "eb_var": eb_var,
            "hard_mean": hard_mean,
            "nobs": len(mem),
        }
    return out


def _choose_positive_mean(scores: dict[str, np.ndarray], actions: list[str], baseline: str = BASELINE_ACTION) -> list[str]:
    mat = np.column_stack([scores[a] for a in actions])
    mat = np.where(np.isfinite(mat), mat, -np.inf)
    best_idx = mat.argmax(axis=1)
    best = mat.max(axis=1)
    return [actions[int(best_idx[k])] if best[k] > 0 else baseline for k in range(len(best))]


def _choose_max_mean(scores: dict[str, np.ndarray], actions: list[str], baseline: str = BASELINE_ACTION) -> list[str]:
    mat = np.column_stack([scores[a] for a in actions])
    mat = np.where(np.isfinite(mat), mat, -np.inf)
    best_idx = mat.argmax(axis=1)
    best = mat.max(axis=1)
    return [actions[int(best_idx[k])] if np.isfinite(best[k]) else baseline for k in range(len(best))]


def _choose_selective(means: dict[str, np.ndarray], variances: dict[str, np.ndarray], actions: list[str], baseline: str = BASELINE_ACTION) -> list[str]:
    mat = np.column_stack([means[a] for a in actions])
    mat = np.where(np.isfinite(mat), mat, -np.inf)
    varmat = np.column_stack([variances[a] for a in actions])
    zmat = mat / np.sqrt(np.maximum(varmat, 1e-16))
    best_idx = mat.argmax(axis=1)
    best = mat.max(axis=1)
    bestz = zmat[np.arange(len(mat)), best_idx]
    return [actions[int(best_idx[k])] if best[k] > 0 and bestz[k] >= Z_CRITICAL else baseline for k in range(len(best))]


def _within_contrast_choices(memory: pd.DataFrame, current: pd.DataFrame, actions: list[str] | None = None) -> list[str]:
    actions = list(CANDIDATE_ACTIONS if actions is None else actions)
    choices = []
    cur_assets = current.asset.to_numpy()
    stats = {}
    for action in actions:
        mem = memory[memory.action == action]
        g = mem.groupby("asset").y.agg(["mean", "count"])
        stats[action] = {str(a): float(r["mean"] * r["count"] / (r["count"] + WITHIN_SHRINKAGE)) for a, r in g.iterrows()}
    for k, asset in enumerate(cur_assets):
        scores = {a: stats[a].get(str(asset), 0.0) for a in actions}
        best = max(scores, key=scores.get)
        choices.append(best if scores[best] > 0 else BASELINE_ACTION)
    return choices


def simulate_policies(rows: pd.DataFrame, validation_assets: list[str], root: bytes, months: list[str] | None = None) -> pd.DataFrame:
    eval_months = VALIDATION_MONTHS if months is None else list(months)
    seed = int.from_bytes(sha256(root + b"fmrb4-policy").digest()[:8], "big")
    rng = np.random.default_rng(seed)
    rows = rows.copy()
    rows["month"] = rows.month.astype(str)
    scaler = fit_feature_scaler(rows)
    contrast_long = build_contrast_long(rows)
    absolute_long = build_absolute_long(rows)
    pre = rows[rows.month < PRETRAIN_END]
    fixed_order = root_action_order(ACTIONS, root, b"fixed-pre2024")
    means = pre[fixed_order].mean()
    fixed_best = str(means.idxmax()) if means.notna().any() else BASELINE_ACTION
    output = []
    for month in eval_months:
        before_c = contrast_long.month < month
        before_a = absolute_long.month < month
        memory_c = contrast_long[before_c]
        memory_a = absolute_long[before_a]
        current = rows[(rows.month == month) & rows.asset.isin(validation_assets)].copy()
        if not len(current):
            continue
        n = len(current)
        candidate_order = root_action_order(CANDIDATE_ACTIONS, root, b"candidate")
        all_order = root_action_order(ACTIONS, root, b"absolute")
        choices: dict[str, list[str]] = {
            "fixed_lam1": [BASELINE_ACTION] * n,
            "fixed_best_pre2024": [fixed_best] * n,
            "uniform": [ACTIONS[int(i)] for i in rng.integers(0, len(ACTIONS), size=n)],
        }
        choices["contrast_within_shrunk"] = _within_contrast_choices(memory_c, current, candidate_order)

        cscores = _fit_action_scores(memory_c, current, scaler, candidate_order)
        hard_means = {a: cscores[a]["hard_mean"] for a in candidate_order}
        eb_means = {a: cscores[a]["eb_mean"] for a in candidate_order}
        eb_vars = {a: cscores[a]["eb_var"] for a in candidate_order}
        choices["contrast_mean_hard"] = _choose_positive_mean(hard_means, candidate_order)
        choices["contrast_mean_eb"] = _choose_positive_mean(eb_means, candidate_order)
        choices["contrast_selective_eb"] = _choose_selective(eb_means, eb_vars, candidate_order)

        placebo_seed = int.from_bytes(sha256(root + b"fmrb4-placebo" + month.encode()).digest()[:8], "big")
        mem_placebo = permute_contexts_within_action(memory_c, placebo_seed)
        pscores = _fit_action_scores(mem_placebo, current, scaler, candidate_order)
        p_means = {a: pscores[a]["eb_mean"] for a in candidate_order}
        p_vars = {a: pscores[a]["eb_var"] for a in candidate_order}
        choices["contrast_placebo_selective_eb"] = _choose_selective(p_means, p_vars, candidate_order)

        ascores = _fit_action_scores(memory_a, current, scaler, all_order)
        abs_means = {a: ascores[a]["eb_mean"] for a in all_order}
        abs_vars = {a: ascores[a]["eb_var"] for a in all_order}
        choices["absolute_mean_eb"] = _choose_max_mean(abs_means, all_order)
        dm = {a: abs_means[a] - abs_means[BASELINE_ACTION] for a in candidate_order}
        dv = {a: abs_vars[a] + abs_vars[BASELINE_ACTION] for a in candidate_order}
        choices["absolute_selective_eb"] = _choose_selective(dm, dv, candidate_order)

        for k, (_, row) in enumerate(current.iterrows()):
            for policy, pol_choices in choices.items():
                action = pol_choices[k]
                output.append({
                    "asset": row.asset,
                    "month": month,
                    "policy": policy,
                    "action": action,
                    "reward": float(row[action]) if np.isfinite(row[action]) else float("nan"),
                })
    return pd.DataFrame(output)



def exclude_contaminated_policy_rows(policy_rows: pd.DataFrame) -> pd.DataFrame:
    keys = zip(policy_rows.asset.astype(str), policy_rows.month.astype(str))
    mask = pd.Series((key in CONTAMINATED_VALIDATION_EPISODES for key in keys), index=policy_rows.index)
    return policy_rows.loc[~mask].copy()


def exclude_contaminated_outcome_rows(rows: pd.DataFrame) -> pd.DataFrame:
    keys = zip(rows.asset.astype(str), rows.month.astype(str))
    mask = pd.Series((key in CONTAMINATED_VALIDATION_EPISODES for key in keys), index=rows.index)
    return rows.loc[~mask].copy()

def oracle_diagnostics(rows: pd.DataFrame, validation_assets: list[str]) -> dict:
    val = rows[rows.asset.isin(validation_assets) & rows.month.astype(str).isin(VALIDATION_MONTHS)]
    val = exclude_contaminated_outcome_rows(val)
    if not len(val):
        return {}
    rewards = val[ACTIONS].to_numpy(float)
    oracle = np.full(len(rewards), np.nan)
    finite_row = np.isfinite(rewards).any(axis=1)
    if finite_row.any():
        oracle[finite_row] = np.nanmax(rewards[finite_row], axis=1)
    baseline = val[BASELINE_ACTION].to_numpy(float)

    def mean_or_nan(x):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        return float(x.mean()) if len(x) else float("nan")

    return {
        "oracle_mean": mean_or_nan(oracle),
        "baseline_mean": mean_or_nan(baseline),
        "uniform_mean": mean_or_nan(rewards),
        "oracle_minus_baseline": mean_or_nan(oracle - baseline),
        "evaluated_episode_count": int(len(val)),
        "excluded_contaminated_episode_count": int(len(CONTAMINATED_VALIDATION_EPISODES)),
    }


def paired_frame(policy_rows: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    x = policy_rows[policy_rows.policy == a][["asset", "month", "reward"]].rename(columns={"reward": "a"})
    y = policy_rows[policy_rows.policy == b][["asset", "month", "reward"]].rename(columns={"reward": "b"})
    z = x.merge(y, on=["asset", "month"], how="inner")
    z["diff"] = z.a - z.b
    return z.dropna(subset=["diff"])


def _mean_diff(df: pd.DataFrame) -> float:
    return float(df["diff"].mean()) if len(df) else float("nan")



def _nanmean_quiet(arr: np.ndarray, axis) -> np.ndarray:
    finite = np.isfinite(arr)
    count = finite.sum(axis=axis)
    total = np.nansum(arr, axis=axis)
    out = np.full(np.shape(total), np.nan, dtype=float)
    np.divide(total, count, out=out, where=count > 0)
    return out

def bootstrap_contrast(diff: pd.DataFrame, root: bytes, name: str, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    # Conservative envelope: asset clusters, contiguous three-month blocks, and
    # joint asset-by-month-block resampling. Replicates are processed in chunks
    # so the 421-asset validation panel does not require multi-GB intermediates.
    seed = int.from_bytes(sha256(root + b"boot" + name.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    diff = diff.dropna(subset=["diff"]).copy()
    if not len(diff):
        return {"mean": float("nan"), "conservative_interval": [float("nan"), float("nan")], "n": 0}
    assets = np.array(sorted(diff.asset.unique()))
    months = np.array(sorted(diff.month.unique()))
    wide = diff.pivot_table(index="asset", columns="month", values="diff", aggfunc="first")
    arr = wide.reindex(index=assets, columns=months).to_numpy(dtype=float)

    block_month_ids = [np.arange(i, min(i + 3, len(months))) for i in range(0, len(months), 3)]
    max_len = max(len(x) for x in block_month_ids)
    nblocks = len(block_month_ids)
    block_index = np.full((nblocks, max_len), -1, dtype=int)
    for bi, ids in enumerate(block_month_ids):
        block_index[bi, :len(ids)] = ids

    asset_stats_parts = []
    month_stats_parts = []
    joint_stats_parts = []
    chunk = 500
    for lo in range(0, replicates, chunk):
        reps = min(chunk, replicates - lo)
        asset_ids = rng.integers(0, len(assets), size=(reps, len(assets)))
        asset_draws = np.take(arr, asset_ids.ravel(), axis=0).reshape(reps, len(assets), arr.shape[1])
        asset_stats_parts.append(_nanmean_quiet(asset_draws, axis=(1, 2)))

        block_ids = rng.integers(0, nblocks, size=(reps, nblocks))
        chosen_month_ids = block_index[block_ids].reshape(reps, -1)
        month_draws = np.full((arr.shape[0], reps, chosen_month_ids.shape[1]), np.nan)
        for col in range(chosen_month_ids.shape[1]):
            ids = chosen_month_ids[:, col]
            valid = ids >= 0
            month_draws[:, valid, col] = arr[:, ids[valid]]
        month_stats_parts.append(_nanmean_quiet(month_draws, axis=(0, 2)))

        safe_month_ids = np.maximum(chosen_month_ids, 0)
        joint_draws = np.take_along_axis(asset_draws, safe_month_ids[:, None, :], axis=2)
        joint_draws = np.where(chosen_month_ids[:, None, :] >= 0, joint_draws, np.nan)
        joint_stats_parts.append(_nanmean_quiet(joint_draws, axis=(1, 2)))

    asset_stats = np.concatenate(asset_stats_parts)
    month_stats = np.concatenate(month_stats_parts)
    joint_stats = np.concatenate(joint_stats_parts)

    def interval(vals):
        arrv = np.asarray(vals, dtype=float)
        arrv = arrv[np.isfinite(arrv)]
        if not len(arrv):
            return float("nan"), float("nan")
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
    threshold = 0.0 if margin is None else margin
    if interval[0] > threshold:
        return "PASS"
    if interval[1] < 0:
        return "FAIL-HARM" if margin is not None else "FAIL"
    if margin is not None and interval[1] < margin:
        return "FAIL-PRACTICAL"
    return "INCONCLUSIVE"


def evaluate_policies(policy_rows: pd.DataFrame, root: bytes, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    contrasts = {
        "C1_fixed_minus_uniform": ("fixed_lam1", "uniform"),
        "C2_contrast_mean_minus_fixed": ("contrast_mean_eb", "fixed_lam1"),
        "C3_selective_minus_contrast_mean": ("contrast_selective_eb", "contrast_mean_eb"),
        "C4_selective_minus_within": ("contrast_selective_eb", "contrast_within_shrunk"),
        "C5_selective_minus_absolute_selective": ("contrast_selective_eb", "absolute_selective_eb"),
        "C6_selective_minus_placebo": ("contrast_selective_eb", "contrast_placebo_selective_eb"),
        "C7_selective_minus_fixed": ("contrast_selective_eb", "fixed_lam1"),
        "C8_selective_minus_absolute_mean": ("contrast_selective_eb", "absolute_mean_eb"),
    }
    out = {}
    for name, (a, b) in contrasts.items():
        out[name] = bootstrap_contrast(paired_frame(policy_rows, a, b), root, name, replicates)
    c5 = out["C5_selective_minus_absolute_selective"]["conservative_interval"]
    c6 = out["C6_selective_minus_placebo"]["conservative_interval"]
    c7 = out["C7_selective_minus_fixed"]["conservative_interval"]
    c8 = out["C8_selective_minus_absolute_mean"]["conservative_interval"]
    c3 = out["C3_selective_minus_contrast_mean"]["conservative_interval"]
    axes = {
        "practical_adaptation": _positive_axis(c7, MARGIN),
        "semantic_context": _positive_axis(c6),
        "paired_contrast_increment": _positive_axis(c5),
        "selective_superiority": _positive_axis(c8),
        "uncertainty_selective_increment": _positive_axis(c3),
    }
    if c7[0] > MARGIN and c6[0] > 0 and c5[0] > 0 and c8[0] > 0:
        decision = "PASS-CONTRAST-SELECTIVE-ADAPTATION"
    elif c7[1] < 0:
        decision = "FAIL-HARM"
    elif c7[1] < MARGIN:
        decision = "FAIL-PRACTICAL"
    else:
        decision = "INCONCLUSIVE"
    return {"contrasts": out, "decision_axes": axes, "decision": decision, "margin": MARGIN, "protocol_version": PROTOCOL_VERSION}
