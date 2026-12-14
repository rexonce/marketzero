"""Public Binance USD-M futures funding-rate archive loader.

Funding rates are essential execution economics for crypto long/short research:
positive funding is paid by longs to shorts, so ignoring it can materially
misstate persistent cross-sectional positions. This loader uses only completed
monthly public archive files; it never fabricates current-month rates.
"""
from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .intraday import TF_MINUTES, _archive_get

FUNDING_BASE = "https://data.binance.vision/data/futures/um/monthly/fundingRate"


def _read_funding_zip(content: bytes) -> list[list]:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        name = zf.namelist()[0]
        df = pd.read_csv(zf.open(name))
    if not {"calc_time", "funding_interval_hours", "last_funding_rate"}.issubset(df.columns):
        raise ValueError("unexpected funding-rate archive schema")
    return df[["calc_time", "funding_interval_hours", "last_funding_rate"]].values.tolist()


def _funding_url(symbol: str, month: pd.Period) -> str:
    return f"{FUNDING_BASE}/{symbol}/{symbol}-fundingRate-{month}.zip"


def _fetch_funding_month(symbol: str, month: pd.Period, proxy: str | None) -> list[list]:
    try:
        r = _archive_get(_funding_url(symbol, month), proxy, timeout=20)
    except Exception:
        return []
    if r.status_code != 200:
        return []
    try:
        return _read_funding_zip(r.content)
    except Exception:
        return []


def funding_cache_path(symbol: str, cache_dir: Path | str) -> Path:
    return Path(cache_dir) / f"{symbol.lower()}_funding.csv"


def load_funding_rates(
    symbol: str,
    start: str | pd.Timestamp = "2020-01-01",
    cache_dir: Path | str = "data/futures_funding",
    *,
    use_proxy: bool = False,
    cache_only: bool = False,
    workers: int = 8,
) -> pd.DataFrame:
    """Load or update one symbol's funding-rate cache.

    Returns columns `calc_time` (UTC timestamp), `funding_interval_hours`, and
    `last_funding_rate`. Missing months are simply absent: they may mean no
    contract, delisting, or archive unavailability and must not be treated as
    zero funding without an explicit economic assumption.
    """
    cache_path = funding_cache_path(symbol, cache_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    if cache_path.exists():
        old = pd.read_csv(cache_path, parse_dates=["calc_time"])
        if len(old):
            frames.append(old)

    if not cache_only:
        start_ts = pd.Timestamp(start)
        first_month = pd.Period(start_ts, freq="M")
        now = pd.Timestamp.utcnow().tz_localize(None)
        last_completed = pd.Period(now, freq="M") - 1
        # Always rescan the requested historical range when network access is
        # allowed. A 404/transport failure from a prior run is not durable
        # contract metadata, and scanning only after the latest cached row would
        # permanently cement both widened-start gaps and transient failures.
        if first_month <= last_completed:
            months = list(pd.period_range(first_month, last_completed, freq="M"))
            proxy = "socks5h://127.0.0.1:10808" if use_proxy else None
            rows: list[list] = []
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                for month_rows in ex.map(lambda m: _fetch_funding_month(symbol, m, proxy), months):
                    rows.extend(month_rows)
            if rows:
                new = pd.DataFrame(rows, columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
                new["calc_time"] = pd.to_datetime(new["calc_time"].astype(np.int64), unit="ms", utc=True).dt.tz_localize(None)
                frames.append(new)
        if len(frames) > (1 if cache_path.exists() else 0) or not cache_path.exists():
            if frames:
                out = pd.concat(frames, ignore_index=True)
                out = out.drop_duplicates("calc_time").sort_values("calc_time")
                out.to_csv(cache_path, index=False)

    if not frames:
        if cache_only:
            raise FileNotFoundError(f"cache-only requested but missing funding cache: {cache_path}")
        return pd.DataFrame(columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates("calc_time").sort_values("calc_time")
    out = out[out["calc_time"] >= pd.Timestamp(start)].reset_index(drop=True)
    return out


def load_funding_panel(
    symbols: list[str],
    dates: pd.DatetimeIndex,
    interval: str,
    start: str | pd.Timestamp = "2020-01-01",
    cache_dir: Path | str = "data/futures_funding",
    *,
    use_proxy: bool = False,
    cache_only: bool = False,
    workers: int = 8,
) -> np.ndarray:
    """Align funding rates to `(T,N)` close timestamps.

    Element `[t,j]` is the funding rate paid/received at or before the close of
    bar `t`; intrabar settlements are assigned to that bar's first following
    close. It is zero when no funding event occurs in that interval. Missing
    contract/archive periods remain zero because this panel alone cannot tell
    whether no futures position existed or data are unavailable.
    """
    mins = TF_MINUTES[interval]
    close_times = dates + pd.Timedelta(minutes=mins)
    close_ms_index = (close_times.astype("int64") // 1_000_000).to_numpy()
    out = np.zeros((len(dates), len(symbols)), dtype=np.float64)
    for j, sym in enumerate(symbols):
        df = load_funding_rates(
            sym, start=start, cache_dir=cache_dir, use_proxy=use_proxy,
            cache_only=cache_only, workers=workers,
        )
        if not len(df):
            continue
        # Archive timestamps occasionally carry a few milliseconds of exchange
        # processing jitter. Funding is economically keyed to the scheduled
        # minute boundary, so round sub-second jitter before aligning to bars.
        ms = (df["calc_time"].astype("int64") // 1_000_000).to_numpy()
        ms = np.rint(ms / 60_000.0).astype(np.int64) * 60_000
        rates = df["last_funding_rate"].astype(float).to_numpy()
        for t_ms, rate in zip(ms, rates):
            # Most settlements occur exactly on 4h closes, but some symbols have
            # temporary 2h funding intervals. An intrabar settlement still hits
            # the portfolio inside that bar, so allocate it to the first close
            # at/after the event rather than dropping it.
            idx = int(np.searchsorted(close_ms_index, int(t_ms), side="left"))
            if idx < len(out):
                out[idx, j] += rate
    return out
