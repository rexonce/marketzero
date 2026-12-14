"""Intraday data pipeline: Binance klines, incremental caching, and causal
multi-timeframe feature fusion.

Network notes: Binance is unreliable from some regions, so fetching supports
a SOCKS5 proxy (e.g. socks5h://127.0.0.1:10808), retries with backoff, and
progressive cache writes -- an interrupted download resumes from the last
completed chunk instead of losing everything.

Causality contract for fused features: a higher-timeframe (HTF) bar's features
become visible to a base bar only once the HTF bar has CLOSED at or before the
base bar's close. Example: the 4h bar 12:00-16:00 is first visible to the 15m
bar opening at 16:00 (its decision happens at 16:15's close) -- never earlier.
"""
from __future__ import annotations

import csv
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TF_MINUTES = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}

PROXY_URL = "socks5h://127.0.0.1:10808"
COLUMNS_CHECK = ["open", "high", "low", "close", "volume"]


def bars_per_year(interval: str) -> int:
    return int(round(365 * 1440 / TF_MINUTES[interval]))


def _proxies(proxy: str | None) -> dict | None:
    if proxy is None:
        return None
    return {"http": proxy, "https": proxy}


def _utc_naive_timestamp(x: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(x)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _get_klines_chunk(symbol: str, interval: str, start_ms: int, end_ms: int,
                      proxy: str | None, retries: int = 6) -> list:
    """One paginated request with exponential-backoff retries."""
    err: Exception | None = None
    endpoints = (
        "https://api.binance.com/api/v3/klines",
        # Public market-data mirror. It uses the same response schema and remains
        # reachable in some regions where the trading API returns HTTP 451.
        "https://data-api.binance.vision/api/v3/klines",
    )
    for attempt in range(retries):
        for endpoint in endpoints:
            # The trading API often needs the configured SOCKS proxy, while the
            # public market-data mirror is usually reachable direct. Try the best
            # network path first for each endpoint, then the other path.
            if endpoint == endpoints[0]:
                network_paths = ([proxy, None] if proxy else [None])
            else:
                network_paths = ([None, proxy] if proxy else [None])
            for net_proxy in network_paths:
                try:
                    r = requests.get(
                        endpoint,
                        params={"symbol": symbol, "interval": interval, "limit": 1000,
                                "startTime": int(start_ms), "endTime": int(end_ms)},
                        proxies=_proxies(net_proxy), timeout=25)
                    if r.status_code in (418, 429):  # rate-limited: back off hard
                        time.sleep(5 * (attempt + 1))
                        continue
                    if r.status_code == 451 and endpoint != endpoints[-1]:
                        err = ConnectionError(f"region blocked: {endpoint}")
                        continue
                    r.raise_for_status()
                    return r.json()
                except Exception as exc:  # noqa: BLE001 - try another path/mirror
                    err = exc
        time.sleep(min(2.0 * (attempt + 1), 12.0))
    raise ConnectionError(f"klines chunk failed after retries: {err}")


def _read_klines_zip(content: bytes) -> list:
    """Parse a Binance Vision kline zip into API-shaped row lists."""
    rows = []
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        name = zf.namelist()[0]
        text = zf.read(name).decode("utf-8")
    for rec in csv.reader(io.StringIO(text)):
        if len(rec) >= 12 and rec[0].isdigit():
            # Binance Vision switched some recent files from millisecond to
            # microsecond timestamps (16 digits). Normalize both to milliseconds.
            scale = 1000 if len(rec[0]) >= 16 else 1
            middle = rec[1:11]
            middle[5] = str(int(rec[6]) // scale)
            rows.append([int(rec[0]) // scale] + middle + [int(rec[11]) // scale])
    return rows


class ArchiveTransportError(ConnectionError):
    """Archive object could not be fetched through either network path."""


def _archive_get(url: str, proxy: str | None, timeout: int) -> requests.Response:
    """Fetch a public archive object, trying direct access before SOCKS.

    The trading-API proxy is not required for Binance Vision and may not even be
    running on a standard install; proxy-only networks are still supported by the
    fallback attempt.
    """
    err: Exception | None = None
    attempts = [None, proxy] if proxy else [None]
    for pxy in attempts:
        try:
            resp = requests.get(url, proxies=_proxies(pxy), timeout=timeout)
            # A direct network path can be blocked by an intermediary even though
            # the object exists. Retry those HTTP blocks through the configured
            # proxy; a real 404 is authoritative and must not be retried forever.
            if pxy is None and proxy is not None and resp.status_code in (401, 403, 407, 418, 429, 451):
                continue
            return resp
        except Exception as exc:  # noqa: BLE001 - try the other network path
            err = exc
    raise ArchiveTransportError(f"archive fetch failed: {err}")


def _fill_archive_gaps(rows: list, interval: str, max_fill: int | None = 2) -> list:
    """Fill isolated missing archive bars as flat-price/zero-volume bars.

    Binance occasionally omits an individual no-trade bar. Filling at most two
    consecutive missing bars matches the cache's existing short-outage policy;
    larger gaps mean missing archive files or delisting and are rejected.
    """
    if len(rows) <= 1 or max_fill is None:
        return list(rows)
    step_ms = int(TF_MINUTES[interval]) * 60_000
    rows = sorted(rows, key=lambda r: int(r[0]))
    out = [rows[0]]
    for row in rows[1:]:
        prev = out[-1]
        gap = int(row[0]) - int(prev[0])
        missing = int(round(gap / step_ms)) - 1
        if missing < 0 or gap % step_ms != 0:
            raise ValueError("archive klines have irregular timestamps")
        if missing > max_fill:
            raise ValueError(
                f"archive klines contain an internal gap of {missing} bars; refusing sparse backfill"
            )
        for k in range(1, missing + 1):
            ot = int(prev[0]) + k * step_ms
            close = str(prev[4])
            out.append([ot, close, close, close, close, "0", ot + step_ms - 1,
                        "0", "0", "0", "0", "0"])
        out.append(row)
    return out


def _get_archive_klines(symbol: str, interval: str, start_ms: int, end_ms: int,
                        proxy: str | None = None, max_fill: int | None = 2,
                        market: str = "spot") -> list:
    """Download public Binance Vision monthly/daily klines for `[start_ms, end_ms)`.

    The static archive remains reachable in regions where the trading API returns
    HTTP 451. Monthly files cover completed months; the current month is assembled
    from completed daily files, so no still-forming bar is ever returned.
    """
    start = pd.to_datetime(int(start_ms), unit="ms", utc=True).tz_localize(None)
    end = pd.to_datetime(int(end_ms), unit="ms", utc=True).tz_localize(None)
    if end <= start:
        return []
    rows = []
    transport_failed = False
    now = pd.Timestamp.utcnow().tz_localize(None)
    current_month = pd.Period(now, freq="M")
    if market == "spot":
        base = "https://data.binance.vision/data/spot"
    elif market == "futures_um":
        base = "https://data.binance.vision/data/futures/um"
    else:
        raise ValueError(f"unsupported archive market: {market}")

    for month in pd.period_range(start, end, freq="M"):
        month_rows: list | None = None
        if month < current_month:
            url = f"{base}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
            try:
                r = _archive_get(url, proxy, timeout=30)
            except ArchiveTransportError:
                # Stop at the first inaccessible object rather than leapfrogging
                # it. Returning only the contiguous prefix lets a later refresh
                # resume at the hole instead of caching beyond it permanently.
                transport_failed = True
                break
            if r.status_code == 200:
                month_rows = _read_klines_zip(r.content)

        if month_rows is None:
            # Current month (or a rare missing monthly file) is available as one
            # zip per completed UTC day. Do not scan ancient missing months day by
            # day: absence there normally means the pair did not exist yet.
            if month < current_month - 1:
                continue
            month_rows = []
            month_start = max(start, month.start_time)
            month_end = min(end, month.end_time)
            for day in pd.date_range(month_start.normalize(), month_end.normalize(), freq="D"):
                if day.normalize() >= now.normalize():
                    continue
                d = day.strftime("%Y-%m-%d")
                url = f"{base}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{d}.zip"
                try:
                    r = _archive_get(url, proxy, timeout=20)
                except ArchiveTransportError:
                    transport_failed = True
                    break
                if r.status_code == 200:
                    month_rows.extend(_read_klines_zip(r.content))

        # A daily-scan failure still leaves a contiguous prefix for that month.
        # Keep it; the next refresh resumes at the hole rather than skipping it.
        rows.extend(month_rows or [])
        if transport_failed:
            break

    # API rows are numeric-like lists; keep only fully closed bars in range.
    out = []
    seen = set()
    for row in rows:
        ot = int(row[0])
        ct = int(row[6])
        if ot >= int(start_ms) and ct < int(end_ms) and ot not in seen:
            seen.add(ot)
            out.append(row)
    out.sort(key=lambda r: int(r[0]))
    return _fill_archive_gaps(out, interval, max_fill=max_fill)


def _rows_to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qv", "trades", "tbb", "tbq", "ignore"])
    df["date"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms",
                                utc=True).dt.tz_localize(None)
    out = df[["date", "open", "high", "low", "close", "volume"]].copy()
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = out[c].astype(float)
    close_ms = df["close_time"].astype(np.int64).to_numpy()
    out["_close_ms"] = close_ms
    return out.set_index("date").sort_index()


def validate_klines(df: pd.DataFrame, interval: str) -> None:
    """Structural sanity: spacing mostly regular, no NaNs, high>=low."""
    mins = TF_MINUTES[interval]
    if len(df) < 10:
        raise ValueError("too few bars")
    gaps = df.index.to_series().diff().dropna()
    expected = pd.Timedelta(minutes=mins)
    frac_irregular = (gaps != expected).mean()
    if frac_irregular > 0.01:
        worst = gaps[gaps != expected]
        raise ValueError(f"{frac_irregular:.1%} irregular bar spacing; e.g.\n{worst.head()}")
    if df[COLUMNS_CHECK].isna().any().any():
        raise ValueError("NaNs in klines frame")
    if not (df["high"] >= df["low"]).all():
        raise ValueError("high < low rows")


def validate_sparse_klines(df: pd.DataFrame) -> None:
    """Integrity checks for intentionally discontinuous point-in-time series."""
    if len(df) < 10:
        raise ValueError("too few bars")
    if df[COLUMNS_CHECK].isna().any().any():
        raise ValueError("NaNs in klines frame")
    if not (df["high"] >= df["low"]).all():
        raise ValueError("high < low rows")


def load_intraday(symbol: str, interval: str, start: str, cache_path: Path,
                  use_proxy: bool = True, progress: bool = False,
                  cache_only: bool = False,
                  allow_sparse: bool = False,
                  ) -> tuple[pd.DataFrame, str]:
    """Incremental-cache loader with resumable progressive downloads.

    Always re-fetches the tail from the last cached bar (which may have been
    incomplete when written). Chunks are merged into the cache as they arrive,
    so a killed download resumes where it stopped. The still-forming final
    bar is never cached."""
    proxy = PROXY_URL if use_proxy else None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = None
    if cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if len(cached) == 0:
            cached = None

    start_naive = _utc_naive_timestamp(start)
    start_ms = int(start_naive.timestamp() * 1000)
    end_ms = int(time.time() * 1000)
    if cache_only:
        if cached is None:
            raise FileNotFoundError(f"cache-only requested but missing cache: {cache_path}")
        if allow_sparse:
            validate_sparse_klines(cached)
        else:
            validate_klines(cached, interval)
        out = cached[cached.index >= start_naive]
        if len(out) < 10:
            raise ValueError(f"cache has fewer than 10 bars at/after start={start}: {cache_path}")
        return out, "cache"

    if cached is not None:
        cursor = int((cached.index[-1] - pd.Timedelta(minutes=TF_MINUTES[interval])).timestamp() * 1000)
        cursor = max(cursor, start_ms)
    else:
        cursor = start_ms

    frames = [cached] if cached is not None else []
    fetched_any = False
    n_chunks = 0
    while cursor < end_ms:
        archive_chunk = False
        try:
            chunk = _get_klines_chunk(
                symbol, interval, cursor, end_ms, proxy,
                retries=1 if cached is not None else 6,
            )
        except Exception:
            # Binance's trading API is region-restricted in some environments
            # (HTTP 451), while the static public data archive remains reachable.
            # Use that archive as a tail fallback before settling for a stale cache.
            try:
                if allow_sparse:
                    chunk = _get_archive_klines(
                        symbol, interval, cursor, end_ms, proxy=proxy, max_fill=None,
                    )
                else:
                    chunk = _get_archive_klines(symbol, interval, cursor, end_ms, proxy=proxy)
                if not chunk:
                    raise ConnectionError("no archive rows")
                archive_chunk = True
            except Exception:
                # A complete local cache remains useful when the exchange/proxy is
                # unreachable. The returned panel ends at its cached timestamp; callers
                # surface that staleness instead of incorrectly discarding the symbol.
                if cached is not None:
                    break
                raise
        if not chunk:
            break
        if archive_chunk and cached is not None:
            cached_open_ms = set((cached.index.astype("int64") // 1_000_000).tolist())
            chunk = [r for r in chunk if int(r[0]) not in cached_open_ms]
            if not chunk:
                break
        n_chunks += 1
        part = _rows_to_df(chunk)
        frames.append(part[COLUMNS_CHECK])
        df_all = pd.concat(frames)
        df_all = df_all[~df_all.index.duplicated(keep="last")].sort_index()
        # never cache the still-forming final bar
        last_close_ms = int(part["_close_ms"].iloc[-1])
        if not archive_chunk and last_close_ms >= end_ms:
            df_all = df_all.iloc[:-1]
        if n_chunks % 10 == 0 or len(chunk) < 1000:
            df_all.to_csv(cache_path)      # progressive write: resume-safe
            frames = [df_all]
        fetched_any = True
        if progress:
            print(f"    {interval}: ..{df_all.index[-1]} ({len(df_all)} bars)", flush=True)
        if archive_chunk or len(chunk) < 1000:
            break
        cursor = int(chunk[-1][0]) + 1
        time.sleep(0.35)                   # gentle pacing against rate limits
    if frames and fetched_any:
        df_final = pd.concat(frames)
        df_final = df_final[~df_final.index.duplicated(keep="last")].sort_index()
        df_final.to_csv(cache_path)
        frames = [df_final]

    if not frames:
        raise ConnectionError(f"no klines for {symbol} {interval}")
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if allow_sparse:
        validate_sparse_klines(df)
    else:
        validate_klines(df, interval)
    df = df[df.index >= start_naive]
    if len(df) < 10:
        raise ValueError(f"fewer than 10 bars at/after start={start} for {symbol} {interval}")
    source = ("cache+tail" if cached is not None else "binance") if fetched_any else "cache"
    return df, source
