"""Public Binance USD-M futures positioning/metrics archive loaders.

The daily metrics files contain five-minute snapshots of open interest, top-trader
and account long/short ratios, and taker long/short volume ratios. They are
research data only: publication latency is not documented precisely, so bar
alignment deliberately uses observations at least several minutes before the
decision close instead of a same-timestamp row.
"""
from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .intraday import TF_MINUTES, _archive_get

METRICS_BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
METRIC_COLUMNS = [
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]


def metrics_day_url(symbol: str, day: pd.Timestamp) -> str:
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    return f"{METRICS_BASE}/{symbol}/{symbol}-metrics-{d}.zip"


def metrics_day_cache_path(symbol: str, day: pd.Timestamp, cache_dir: Path | str) -> Path:
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    return Path(cache_dir) / symbol / f"{symbol}-metrics-{d}.zip"


def read_metrics_zip(content: bytes) -> pd.DataFrame:
    """Parse one daily metrics zip into a timestamped DataFrame."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise ValueError("unexpected metrics archive file count")
        df = pd.read_csv(zf.open(names[0]))
    required = {"create_time", "symbol", *METRIC_COLUMNS}
    if not required.issubset(df.columns):
        raise ValueError("unexpected futures metrics archive schema")
    out = df[["create_time", *METRIC_COLUMNS]].copy()
    out["create_time"] = pd.to_datetime(out["create_time"])
    for col in METRIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    return out.drop_duplicates("create_time").sort_values("create_time").reset_index(drop=True)


def _fetch_or_read_metrics_day(
    symbol: str,
    day: pd.Timestamp,
    cache_dir: Path | str,
    proxy: str | None,
    cache_only: bool,
) -> pd.DataFrame | None:
    path = metrics_day_cache_path(symbol, day, cache_dir)
    content = None
    if path.exists():
        content = path.read_bytes()
    elif not cache_only:
        try:
            r = _archive_get(metrics_day_url(symbol, day), proxy, timeout=20)
        except Exception:
            return None
        if r.status_code != 200:
            return None
        content = r.content
        try:
            read_metrics_zip(content)
        except Exception:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".zip.tmp")
        tmp.write_bytes(content)
        tmp.replace(path)
    if content is None:
        return None
    try:
        return read_metrics_zip(content)
    except Exception:
        return None


def metrics_frame_cache_path(symbol: str, cache_dir: Path | str) -> Path:
    return Path(cache_dir) / f"{symbol.lower()}_metrics.pkl.gz"


def _has_interior_day_gaps(frame: pd.DataFrame) -> bool:
    if len(frame) < 2:
        return False
    days = pd.Index(frame["create_time"].dt.normalize().unique()).sort_values()
    if len(days) < 2:
        return False
    expected = pd.date_range(days[0], days[-1], freq="D")
    return len(expected) != len(days)


def _partial_boundary_days(frame: pd.DataFrame, expected_rows: int = 288) -> set[pd.Timestamp]:
    if not len(frame):
        return set()
    counts = frame.groupby(frame["create_time"].dt.normalize()).size().sort_index()
    out = set()
    for day in (counts.index[0], counts.index[-1]):
        if int(counts.loc[day]) != int(expected_rows):
            out.add(pd.Timestamp(day))
    return out


def load_futures_metrics(
    symbol: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: Path | str = "data/futures_metrics",
    *,
    use_proxy: bool = False,
    cache_only: bool = False,
    workers: int = 8,
) -> pd.DataFrame:
    """Load one symbol's five-minute futures metrics for an inclusive date range.

    Missing days are absent rather than zero-filled. This distinction matters:
    absence can mean no contract, an archive gap, or a transient download failure,
    while a real ratio/open-interest value is observed market positioning data.
    """
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if end_ts < start_ts:
        raise ValueError("metrics end precedes start")
    frame_path = metrics_frame_cache_path(symbol, cache_dir)
    cached_base = None
    if frame_path.exists():
        try:
            cached = pd.read_pickle(frame_path)
            if len(cached) and not _has_interior_day_gaps(cached):
                cached_base = cached
                partial_boundary_days = {
                    d for d in _partial_boundary_days(cached)
                    if start_ts <= d <= end_ts
                }
                cache_covers_range = (
                    cached["create_time"].min() <= start_ts
                    and cached["create_time"].max() >= end_ts + pd.Timedelta(days=1) - pd.Timedelta(minutes=5)
                )
                if cache_covers_range and not partial_boundary_days:
                    out = cached[(cached["create_time"] >= start_ts) & (cached["create_time"] < end_ts + pd.Timedelta(days=1))]
                    return out.reset_index(drop=True)
        except Exception:
            cached_base = None
    all_days = list(pd.date_range(start_ts, end_ts, freq="D"))
    if cached_base is not None and len(cached_base):
        first_cached_day = cached_base["create_time"].min().normalize()
        last_cached_day = cached_base["create_time"].max().normalize()
        partial_boundary_days = {
            d for d in _partial_boundary_days(cached_base)
            if start_ts <= d <= end_ts
        }
        days = [
            d for d in all_days
            if d < first_cached_day or d > last_cached_day or pd.Timestamp(d) in partial_boundary_days
        ]
    else:
        days = all_days
    proxy = "socks5h://127.0.0.1:10808" if use_proxy else None

    def one(day):
        return _fetch_or_read_metrics_day(symbol, day, cache_dir, proxy, cache_only)

    if workers > 1 and len(days) > 1:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            frames = list(ex.map(one, days))
    else:
        frames = [one(day) for day in days]
    frames = [x for x in frames if x is not None and len(x)]
    if cached_base is not None and len(cached_base):
        frames.append(cached_base)
    if not frames:
        return pd.DataFrame(columns=["create_time", *METRIC_COLUMNS])
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates("create_time").sort_values("create_time").reset_index(drop=True)
    out = combined[(combined["create_time"] >= start_ts) & (combined["create_time"] < end_ts + pd.Timedelta(days=1))].reset_index(drop=True)
    cache_frame = combined if cached_base is not None else out
    if not cache_only and len(cache_frame) and not _has_interior_day_gaps(cache_frame):
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        cache_frame.to_pickle(frame_path, compression="gzip")
    return out


def align_metrics_to_bars(
    frame: pd.DataFrame,
    dates: pd.DatetimeIndex,
    interval: str,
    *,
    observation_lag_minutes: int = 5,
    max_staleness_minutes: int = 60,
) -> pd.DataFrame:
    """Align five-minute metrics conservatively to bar-open decision rows.

    Row `t` in the result corresponds to decision bar `dates[t]` and uses the
    latest metric at or before `close[t] - observation_lag`. This preserves a
    small publication/execution buffer and never uses a metric timestamped at or
    after the decision close. Stale observations older than `max_staleness` are
    treated as missing.
    """
    if len(frame) == 0:
        return pd.DataFrame(
            np.nan,
            index=pd.Index(dates, name="date"),
            columns=["metric_time", *METRIC_COLUMNS],
        )
    mins = TF_MINUTES[interval]
    close_times = pd.Series(dates + pd.Timedelta(minutes=mins), name="target_time")
    target = close_times - pd.Timedelta(minutes=int(observation_lag_minutes))
    left = pd.DataFrame({"target_time": target.to_numpy()})
    right = frame.sort_values("create_time")
    merged = pd.merge_asof(
        left,
        right,
        left_on="target_time",
        right_on="create_time",
        direction="backward",
        tolerance=pd.Timedelta(minutes=int(max_staleness_minutes)),
    )
    out = merged.rename(columns={"create_time": "metric_time"})
    out.index = pd.Index(dates, name="date")
    return out[["metric_time", *METRIC_COLUMNS]]


def load_futures_metrics_panel(
    symbols: list[str],
    dates: pd.DatetimeIndex,
    interval: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: Path | str = "data/futures_metrics",
    *,
    use_proxy: bool = False,
    cache_only: bool = False,
    workers: int = 8,
    observation_lag_minutes: int = 5,
) -> np.ndarray:
    """Load `(T,N,C)` causal futures metrics aligned to decision bars."""
    cols = []
    for sym in symbols:
        frame = load_futures_metrics(
            sym, start, end, cache_dir,
            use_proxy=use_proxy, cache_only=cache_only, workers=workers,
        )
        aligned = align_metrics_to_bars(
            frame, dates, interval,
            observation_lag_minutes=observation_lag_minutes,
        )
        cols.append(aligned[METRIC_COLUMNS].to_numpy(dtype=np.float32))
    return np.stack(cols, axis=1).astype(np.float32)

POSITIONING_FEATURE_NAMES = [
    "crowd_toptrader_count_z",
    "crowd_toptrader_size_z",
    "crowd_all_count_z",
    "taker_flow_z",
    "oi_change_1d_z",
    "oi_change_3d_z",
    "crowd_composite_z",
]


def _log_positive(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    valid = np.isfinite(x) & (x > 0.0)
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[valid] = np.log(x[valid])
    return out


def build_positioning_features(
    metrics_panel: np.ndarray,
    active: np.ndarray,
    *,
    bars_per_day: int = 6,
    smooth_bars: int | None = None,
) -> np.ndarray:
    """Build causal cross-sectional positioning features from aligned metrics.

    Positive crowd/taker values mean more long crowdedness or buying pressure;
    the sign convention is descriptive, not a trading signal by itself. Ratio
    snapshots are z-scored cross-sectionally, then smoothed causally. Open-interest
    changes use trailing log differences and are not same-bar funding or price
    inputs. Invalid metric observations remain NaN rather than becoming zero.
    """
    panel = np.asarray(metrics_panel, dtype=np.float64)
    active = active.astype(bool)
    if panel.ndim != 3 or panel.shape[:2] != active.shape or panel.shape[2] != len(METRIC_COLUMNS):
        raise ValueError("metrics panel must have shape (T,N,len(METRIC_COLUMNS)) matching active")
    bars_per_day = max(1, int(bars_per_day))
    smooth_bars = max(1, int(smooth_bars if smooth_bars is not None else 3 * bars_per_day))

    from .ml_alpha import causal_smooth_masked_signal, _masked_z

    def smooth_z(logx: np.ndarray) -> np.ndarray:
        valid = active & np.isfinite(logx)
        z = _masked_z(np.where(valid, logx, 0.0), valid)
        return causal_smooth_masked_signal(z, valid, smooth_bars)

    top_count = smooth_z(_log_positive(panel[:, :, 2]))
    top_size = smooth_z(_log_positive(panel[:, :, 3]))
    all_count = smooth_z(_log_positive(panel[:, :, 4]))
    taker = smooth_z(_log_positive(panel[:, :, 5]))

    # Use base-asset open interest, not quote-currency OI value: the latter
    # changes mechanically with price even when no position opened or closed.
    logoi = _log_positive(panel[:, :, 0])
    oi_changes = []
    for window in (bars_per_day, 3 * bars_per_day):
        ch = np.full_like(logoi, np.nan, dtype=np.float64)
        ch[window:] = logoi[window:] - logoi[:-window]
        valid = active & np.isfinite(ch)
        oi_changes.append(_masked_z(np.where(valid, ch, 0.0), valid))

    crowd_parts = np.stack([top_count, top_size, all_count], axis=2)
    crowd_count = np.isfinite(crowd_parts).sum(axis=2)
    crowd_sum = np.where(np.isfinite(crowd_parts), crowd_parts, 0.0).sum(axis=2)
    crowd_mean = np.where(crowd_count > 0, crowd_sum / np.maximum(crowd_count, 1), np.nan)
    crowd_valid = active & np.isfinite(crowd_mean)
    crowd = _masked_z(np.where(crowd_valid, crowd_mean, 0.0), crowd_valid)
    return np.stack([
        top_count, top_size, all_count, taker,
        oi_changes[0], oi_changes[1], crowd,
    ], axis=2).astype(np.float32)
