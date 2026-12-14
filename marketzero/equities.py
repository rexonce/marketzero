"""Multi-asset U.S. equities data pipeline: adjusted OHLCV, calendar alignment,
and causal cross-sectional features.

Causality contract: every feature at row t uses bars with index <= t (known at
the close of trading day t). In next-open execution mode, orders decided after
close[t] fill at open[t+1] and accrue open[t+1] -> open[t+2], closing the
close-fill lookahead gap.

Survivorship-bias warning: static lists of currently liquid U.S. stocks omit
delisted/bankrupt historical constituents. Free Yahoo Finance data is suitable
for research prototyping; survivorship-bias-free data (e.g. Norgate, Sharadar,
CRSP) is required before trusting historical live-capital conclusions.
"""
from __future__ import annotations

import io
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DEFAULT_US_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "JPM", "XOM", "UNH", "SPY",
]

SURVIVORSHIP_WARNING = (
    "Static equity ticker list in use: results carry survivorship bias until "
    "evaluated on a point-in-time constituent dataset (e.g. Norgate/Sharadar/CRSP)."
)


@dataclass
class EquityUniverse:
    """Aligned multi-asset daily OHLCV panel for N equities over T trading days."""
    symbols: list[str]
    dates: pd.DatetimeIndex
    open: np.ndarray                 # (T, N) split/dividend-adjusted open
    high: np.ndarray                 # (T, N)
    low: np.ndarray                  # (T, N)
    close: np.ndarray                # (T, N) split/dividend-adjusted close
    volume: np.ndarray               # (T, N)
    close_to_close_ret: np.ndarray   # (T, N) log(close[t] / close[t-1])
    open_to_open_ret: np.ndarray     # (T, N) log(open[t] / open[t-1])
    close_to_open_ret: np.ndarray    # (T, N) log(open[t] / close[t-1])
    open_to_close_ret: np.ndarray    # (T, N) log(close[t] / open[t])
    source: str
    survivorship_warning: str = SURVIVORSHIP_WARNING
    # Optional point-in-time tradability mask. Rectangular price arrays remain
    # finite for numerical operators, but inactive assets must be excluded from
    # universe construction, ranking, and target weights. `None` means always active.
    active: np.ndarray | None = None

    @property
    def n_bars(self) -> int:
        return int(self.close.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.close.shape[1])


def slice_equity_universe(universe: EquityUniverse, start: int = 0, end: int | None = None) -> EquityUniverse:
    """Return a causally truncated contiguous slice of an aligned panel."""
    end = universe.n_bars if end is None else min(int(end), universe.n_bars)
    start = max(0, int(start))
    if end <= start:
        raise ValueError("empty equity universe slice")
    active = universe.active[start:end].copy() if universe.active is not None else None
    return EquityUniverse(
        symbols=list(universe.symbols),
        dates=universe.dates[start:end],
        open=universe.open[start:end].copy(),
        high=universe.high[start:end].copy(),
        low=universe.low[start:end].copy(),
        close=universe.close[start:end].copy(),
        volume=universe.volume[start:end].copy(),
        close_to_close_ret=universe.close_to_close_ret[start:end].copy(),
        open_to_open_ret=universe.open_to_open_ret[start:end].copy(),
        close_to_open_ret=universe.close_to_open_ret[start:end].copy(),
        open_to_close_ret=universe.open_to_close_ret[start:end].copy(),
        source=universe.source,
        survivorship_warning=universe.survivorship_warning,
        active=active,
    )


def _adjust_ohlc(df: pd.DataFrame, adjclose: pd.Series | None) -> pd.DataFrame:
    """Apply split & dividend adjustment ratio (adjclose / close) to OHLC."""
    out = df.copy()
    if adjclose is None:
        return out
    adj = pd.to_numeric(adjclose, errors="coerce")
    close = out["close"]
    valid = (close > 0) & (adj > 0) & adj.notna()
    ratio = pd.Series(1.0, index=out.index, dtype=float)
    ratio.loc[valid] = adj.loc[valid] / close.loc[valid]
    for col in ("open", "high", "low", "close"):
        out[col] = out[col] * ratio
    return out


def fetch_yahoo_equity_daily(symbol: str, start: str, end: str | None = None,
                             retries: int = 3, timeout: int = 20) -> pd.DataFrame:
    """Fetch split/dividend-adjusted daily OHLCV for a U.S. equity from Yahoo."""
    t1 = int(pd.Timestamp(start).timestamp())
    t2 = int(pd.Timestamp(end).timestamp() if end else pd.Timestamp.now().timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"period1": t1, "period2": t2, "interval": "1d", "events": "div,splits"}
    headers = {"User-Agent": "Mozilla/5.0 (marketzero research)"}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            r.raise_for_status()
            payload = r.json()["chart"]["result"][0]
            ts = payload["timestamp"]
            quote = payload["indicators"]["quote"][0]
            adj_list = payload["indicators"].get("adjclose")
            adjclose = adj_list[0].get("adjclose") if adj_list else None
            dates = (
                pd.to_datetime(ts, unit="s", utc=True)
                .tz_convert("America/New_York")
                .tz_localize(None)
                .normalize()
            )
            df = pd.DataFrame(
                {
                    "date": dates,
                    "open": quote["open"],
                    "high": quote["high"],
                    "low": quote["low"],
                    "close": quote["close"],
                    "volume": quote["volume"],
                }
            )
            if adjclose is not None and len(adjclose) == len(df):
                df["adjclose"] = adjclose
            df = df.dropna(subset=["open", "close"])
            df = df[(df["open"] > 0) & (df["close"] > 0)]
            df = df.set_index("date").astype(float)
            df = df.groupby(level=0).last().sort_index()
            adj_s = df.pop("adjclose") if "adjclose" in df.columns else None
            return _adjust_ohlc(df, adj_s)
        except Exception as exc:  # noqa: BLE001 - retry transient network issues
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise ConnectionError(f"Yahoo equity fetch failed for {symbol}: {last_err}")


def _build_universe(symbols: list[str], frames: dict[str, pd.DataFrame],
                    source: str, warn_survivorship: bool = True) -> EquityUniverse:
    """Align per-ticker DataFrames to their common U.S. trading-day calendar."""
    common_idx: pd.DatetimeIndex | None = None
    for sym in symbols:
        idx = pd.DatetimeIndex(frames[sym].index).sort_values().unique()
        common_idx = idx if common_idx is None else common_idx.intersection(idx)
    if common_idx is None or len(common_idx) < 5:
        raise ValueError(f"insufficient overlapping trading days across {symbols}")
    common_idx = common_idx.sort_values()

    T, N = len(common_idx), len(symbols)
    op = np.empty((T, N), dtype=np.float64)
    hi = np.empty((T, N), dtype=np.float64)
    lo = np.empty((T, N), dtype=np.float64)
    cl = np.empty((T, N), dtype=np.float64)
    vo = np.empty((T, N), dtype=np.float64)
    for k, sym in enumerate(symbols):
        sub = frames[sym].reindex(common_idx)
        op[:, k] = sub["open"].to_numpy(dtype=np.float64)
        hi[:, k] = sub["high"].to_numpy(dtype=np.float64)
        lo[:, k] = sub["low"].to_numpy(dtype=np.float64)
        cl[:, k] = sub["close"].to_numpy(dtype=np.float64)
        vo[:, k] = np.nan_to_num(sub["volume"].to_numpy(dtype=np.float64), nan=0.0)

    c2c = np.zeros((T, N), dtype=np.float64)
    o2o = np.zeros((T, N), dtype=np.float64)
    c2o = np.zeros((T, N), dtype=np.float64)
    o2c = np.log(np.maximum(cl, 1e-12) / np.maximum(op, 1e-12))
    c2c[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))
    o2o[1:] = np.log(np.maximum(op[1:], 1e-12) / np.maximum(op[:-1], 1e-12))
    c2o[1:] = np.log(np.maximum(op[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))

    if warn_survivorship and not source.startswith("synthetic"):
        warnings.warn(SURVIVORSHIP_WARNING, UserWarning, stacklevel=2)

    return EquityUniverse(
        symbols=list(symbols),
        dates=common_idx,
        open=op,
        high=hi,
        low=lo,
        close=cl,
        volume=vo,
        close_to_close_ret=c2c,
        open_to_open_ret=o2o,
        close_to_open_ret=c2o,
        open_to_close_ret=o2c,
        source=source,
    )


def synthetic_equity_universe(symbols: list[str] | None = None,
                              n_days: int = 1500,
                              seed: int = 7) -> EquityUniverse:
    """Correlated multi-stock synthetic U.S. equity panel (business-day calendar).

    Models a regime-switching common market factor, stock-specific betas and
    idiosyncratic volatility, plus realistic overnight gaps and intraday ranges.
    For wiring/testing only -- not real market data.
    """
    syms = list(symbols) if symbols else list(DEFAULT_US_UNIVERSE[:5])
    rng = np.random.default_rng(seed)
    N = len(syms)
    T = n_days
    dates = pd.date_range("2018-01-02", periods=T, freq="B", name="date")

    # Market factor with bull/bear regimes and vol clustering
    mkt_logv = np.zeros(T)
    mkt_drift = np.zeros(T)
    regime = 0
    for t in range(T):
        mkt_drift[t] = 0.0005 if regime == 0 else -0.0007
        if rng.random() > 0.985:
            regime = 1 - regime
        mkt_logv[t] = 0.92 * mkt_logv[t - 1] + 0.08 * np.log(0.011) + 0.10 * rng.standard_normal()
    mkt_ret = mkt_drift + np.exp(mkt_logv) * rng.standard_normal(T)
    mkt_jumps = (rng.random(T) < 0.006) * rng.normal(0.0, 0.04, T)
    mkt_ret += mkt_jumps

    betas = rng.uniform(0.7, 1.35, size=N)
    idio_vol = rng.uniform(0.008, 0.018, size=N)
    alpha = rng.normal(0.0, 0.00015, size=N)

    frames: dict[str, pd.DataFrame] = {}
    for k, sym in enumerate(syms):
        tot_ret = alpha[k] + betas[k] * mkt_ret + idio_vol[k] * rng.standard_normal(T)
        # Split daily return into overnight gap (~35% var) and intraday (~65% var)
        gap = 0.35 * tot_ret + 0.003 * rng.standard_normal(T)
        close = 100.0 * np.exp(np.cumsum(tot_ret))
        prev_close = np.concatenate([[100.0], close[:-1]])
        open_px = np.maximum(prev_close * np.exp(gap), 1e-3)
        spread = np.abs(rng.normal(0.0, 0.007, T))
        high = np.maximum(open_px, close) * np.exp(spread)
        low = np.minimum(open_px, close) * np.exp(-spread)
        vol = rng.integers(500_000, 20_000_000, size=T).astype(float)
        frames[sym] = pd.DataFrame(
            {"open": open_px, "high": high, "low": low, "close": close, "volume": vol},
            index=dates,
        )
    return _build_universe(syms, frames, source="synthetic", warn_survivorship=False)


def load_equity_universe(symbols: list[str], start: str, cache_dir: str | Path,
                         force_synthetic: bool = False,
                         synthetic_days: int = 1500,
                         synthetic_seed: int = 7,
                         min_bars: int = 200,
                         warn_survivorship: bool = True) -> EquityUniverse:
    """Load an aligned multi-ticker U.S. equity universe with local CSV caching.

    Never mixes real and synthetic tickers in the same universe: if any ticker
    cannot be loaded from cache or Yahoo, the entire universe falls back cleanly
    to `synthetic_equity_universe`.
    """
    syms = [s.strip().upper() for s in symbols if s.strip()]
    if not syms:
        raise ValueError("symbols must be a non-empty list of tickers")
    if force_synthetic:
        return synthetic_equity_universe(syms, synthetic_days, synthetic_seed)

    cdir = Path(cache_dir)
    req_start = pd.Timestamp(start)
    frames: dict[str, pd.DataFrame] = {}
    sources: set[str] = set()
    cached_starts: dict[str, pd.Timestamp] = {}
    try:
        for sym in syms:
            cpath = cdir / f"{sym.lower().replace('-', '_')}_1d.csv"
            if cpath.exists():
                df = pd.read_csv(cpath, index_col=0, parse_dates=True).sort_index()
                covers_start = (
                    len(df) > 0
                    and df.index.min() <= req_start + pd.Timedelta(days=10)
                )
                sub = df.loc[req_start:] if covers_start else df.iloc[0:0]
                if len(sub) >= min_bars and {"open", "high", "low", "close", "volume"} <= set(sub.columns):
                    frames[sym] = sub
                    sources.add("cache")
                    cached_starts[sym] = df.index.min()
                    continue
            df = fetch_yahoo_equity_daily(sym, start)
            buf = io.StringIO()
            df.to_csv(buf)
            cdir.mkdir(parents=True, exist_ok=True)
            cpath.write_text(buf.getvalue(), encoding="utf-8")
            frames[sym] = df.loc[req_start:]
            sources.add("yahoo")

        # If any ticker fetched fresher dates from Yahoo, refresh stale cached tickers
        # from the earlier of req_start and the cached first date so older history is preserved.
        if "yahoo" in sources and cached_starts:
            freshest = max(frames[s].index.max() for s in syms)
            for sym, prev_min in cached_starts.items():
                if frames[sym].index.max() < freshest:
                    fetch_start = min(req_start, prev_min).strftime("%Y-%m-%d")
                    df = fetch_yahoo_equity_daily(sym, fetch_start)
                    cpath = cdir / f"{sym.lower().replace('-', '_')}_1d.csv"
                    buf = io.StringIO()
                    df.to_csv(buf)
                    cdir.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(buf.getvalue(), encoding="utf-8")
                    frames[sym] = df.loc[req_start:]
    except ConnectionError:
        u = synthetic_equity_universe(syms, synthetic_days, synthetic_seed)
        u.source = "synthetic (network unavailable)"
        return u

    src = "yahoo" if "yahoo" in sources else "cache"
    return _build_universe(syms, frames, source=src, warn_survivorship=warn_survivorship)


def compute_equity_features(universe: EquityUniverse,
                            feat_window: int = 5) -> tuple[np.ndarray, list[str]]:
    """Causal per-asset + cross-sectional feature tensor of shape (T, N, F).

    Every value at row t uses only bars <= t (known at close of day t).
    """
    T, N = universe.n_bars, universe.n_assets
    idx = universe.dates
    per_asset: list[np.ndarray] = []
    names: list[str] = []

    ret5_panel = np.zeros((T, N), dtype=np.float64)
    ret20_panel = np.zeros((T, N), dtype=np.float64)
    vol20_panel = np.zeros((T, N), dtype=np.float64)

    for k in range(N):
        c = pd.Series(universe.close[:, k], index=idx)
        h = pd.Series(universe.high[:, k], index=idx)
        lo = pd.Series(universe.low[:, k], index=idx)
        v = pd.Series(universe.volume[:, k], index=idx)
        lr = pd.Series(universe.close_to_close_ret[:, k], index=idx)

        f = pd.DataFrame(index=idx)
        f["ret_1d"] = lr
        for lag in range(1, feat_window + 1):
            f[f"ret_lag{lag}"] = lr.shift(lag)
        f["overnight_gap"] = universe.close_to_open_ret[:, k]
        f["intraday_ret"] = universe.open_to_close_ret[:, k]
        r5 = np.log(c / c.shift(5))
        r20 = np.log(c / c.shift(20))
        f["ret_5d"] = r5
        f["ret_20d"] = r20
        for w in (20, 50, 200):
            sma = c.rolling(w).mean()
            f[f"px_vs_sma{w}"] = c / sma - 1.0
        vol20 = lr.rolling(20).std()
        f["vol20"] = vol20
        prev_c = c.shift(1)
        tr = pd.concat([(h - lo), (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
        f["atr14"] = tr.rolling(14).mean() / c
        delta = c.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        f["rsi14"] = (gain / (gain + loss + 1e-12)) - 0.5
        dvol = v * c
        f["dvol_ratio20"] = np.log((dvol + 1.0) / (dvol.rolling(20).mean() + 1.0))

        f = f.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
        if not names:
            names = list(f.columns)
        per_asset.append(f.to_numpy(dtype=np.float64))
        ret5_panel[:, k] = np.nan_to_num(r5.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        ret20_panel[:, k] = np.nan_to_num(r20.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        vol20_panel[:, k] = np.nan_to_num(vol20.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    # Shape (T, N, F_asset)
    asset_feats = np.stack(per_asset, axis=1)

    # Cross-sectional features across the N stocks on each day t (strictly causal)
    def _cs_zscore(panel: np.ndarray) -> np.ndarray:
        if panel.shape[1] <= 1:
            return np.zeros_like(panel)
        mu = panel.mean(axis=1, keepdims=True)
        sd = np.maximum(panel.std(axis=1, keepdims=True), 1e-8)
        return (panel - mu) / sd

    cs_ret5 = _cs_zscore(ret5_panel)
    cs_ret20 = _cs_zscore(ret20_panel)
    cs_vol20 = _cs_zscore(vol20_panel)
    cs_rel_ret1 = universe.close_to_close_ret - universe.close_to_close_ret.mean(axis=1, keepdims=True)

    cs_feats = np.stack([cs_ret5, cs_ret20, cs_vol20, cs_rel_ret1], axis=-1)
    names.extend(["cs_ret5_z", "cs_ret20_z", "cs_vol20_z", "cs_rel_ret1"])

    out = np.concatenate([asset_feats, cs_feats], axis=-1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out, names


@dataclass
class PanelFeatureScaler:
    """Leakage-free per-feature standardization for (T, N, F) equity panels."""
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, feats: np.ndarray) -> "PanelFeatureScaler":
        flat = np.asarray(feats, dtype=np.float64).reshape(-1, feats.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = np.maximum(flat.std(axis=0), 1e-8)
        return self

    def transform(self, feats: np.ndarray) -> np.ndarray:
        arr = np.asarray(feats, dtype=np.float64)
        return ((arr - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, d: dict) -> "PanelFeatureScaler":
        return cls(np.array(d["mean"], dtype=np.float64),
                   np.array(d["std"], dtype=np.float64))
