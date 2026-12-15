"""Public OKX swap market-data helpers for cross-exchange forward research.

OKX data are not a substitute for Binance execution validation. They are useful
because the public API is reachable where Binance futures endpoints are blocked,
making them suitable for explicitly marked cross-exchange paper falsification.
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np
import requests

OKX_BASE = "https://www.okx.com"


def swap_inst_id(symbol: str) -> str:
    """Convert Binance-style `BTCUSDT` to OKX `BTC-USDT-SWAP`."""
    sym = symbol.upper()
    if sym.endswith("USDT"):
        return f"{sym[:-4]}-USDT-SWAP"
    raise ValueError(f"unsupported USDT symbol: {symbol}")


def xstock_inst_id(symbol: str) -> str:
    """Convert Binance-style `NVDAUSDT` to the tokenized-stock spot `XNVDA-USDT`."""
    sym = symbol.upper()
    if sym.endswith("USDT"):
        return f"X{sym[:-4]}-USDT"
    raise ValueError(f"unsupported USDT symbol: {symbol}")


def binance_symbol(inst_id: str) -> str:
    return inst_id.replace("-USDT-SWAP", "USDT")


def _get_json(path: str, params: dict, timeout: int = 15) -> list:
    resp = requests.get(OKX_BASE + path, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if str(payload.get("code")) != "0":
        raise ValueError(f"OKX API error {payload.get('code')}: {payload.get('msg')}")
    return payload.get("data", [])


def fetch_swap_instrument(symbol: str) -> dict:
    """Fetch public OKX linear-swap instrument metadata."""
    rows = _get_json("/api/v5/public/instruments", {
        "instType": "SWAP", "instId": swap_inst_id(symbol),
    })
    if not rows:
        raise ValueError(f"no OKX swap instrument for {symbol}")
    return rows[0]


def fetch_position_tiers(symbol: str, td_mode: str = "cross") -> list[dict]:
    """Fetch public margin tiers for one USDT-margined equity perpetual."""
    base = symbol.upper().removesuffix("USDT")
    return _get_json("/api/v5/public/position-tiers", {
        "instType": "SWAP",
        "instFamily": f"{base}-USDT",
        "tdMode": td_mode,
    })


def fetch_discount_rate_schedule(asset: str) -> dict:
    """Fetch the public collateral discount schedule for one asset/xstock."""
    rows = _get_json("/api/v5/public/discount-rate-interest-free-quota", {
        "ccy": asset.upper(),
    })
    return rows[0] if rows else {}


def select_numeric_tier(tiers: list[dict], quantity: float) -> dict:
    """Select the first public tier whose maximum size covers `quantity`."""
    quantity = float(quantity)
    ordered = sorted(tiers, key=lambda row: float(row.get("tier") or 0.0))
    for row in ordered:
        max_sz = row.get("maxSz", row.get("maxAmt"))
        if max_sz in (None, ""):
            continue
        if quantity <= float(max_sz):
            return row
    return ordered[-1] if ordered else {}


def fetch_order_book_inst(inst_id: str, depth: int = 20) -> dict:
    """Fetch one public OKX order-book snapshot for any instrument id."""
    rows = _get_json("/api/v5/market/books", {
        "instId": inst_id, "sz": str(int(depth)),
    })
    if not rows:
        raise ValueError(f"no OKX order book for {inst_id}")
    return rows[0]


def fetch_order_book(symbol: str, depth: int = 20) -> dict:
    """Fetch one public OKX swap order-book snapshot."""
    return fetch_order_book_inst(swap_inst_id(symbol), depth=depth)


def fetch_corporate_actions(symbol: str, limit: int = 100, max_pages: int = 20) -> list[dict]:
    """Fetch corporate-action events affecting an equity perpetual or linked xstock."""
    after = None
    events: list[dict] = []
    for _ in range(max(1, int(max_pages))):
        params = {"instId": swap_inst_id(symbol), "limit": str(int(limit))}
        if after is not None:
            params["after"] = str(after)
        rows = _get_json("/api/v5/public/corporate-actions", params)
        if not rows:
            break
        page = rows[0]
        events.extend(page.get("events", []))
        after = page.get("nextAfter")
        if not after:
            break
    return events


def fetch_all_corporate_actions(limit: int = 100, max_pages: int = 20) -> list[dict]:
    """Fetch currently queryable corporate-action events across stock-backed instruments."""
    after = None
    events: list[dict] = []
    pages = 0
    for _ in range(max(1, int(max_pages))):
        params = {"limit": str(int(limit))}
        if after is not None:
            params["after"] = str(after)
        rows = _get_json("/api/v5/public/corporate-actions", params)
        if not rows:
            break
        pages += 1
        page = rows[0]
        events.extend(page.get("events", []))
        after = page.get("nextAfter")
        if not after:
            break
    if after and pages >= int(max_pages):
        raise ValueError("corporate-action response truncated at max_pages")
    return events


def corporate_actions_for_symbol(symbol: str, events: list[dict]) -> list[dict]:
    """Filter corporate-action events to a base symbol's spot/perp instruments."""
    base = symbol.upper().removesuffix("USDT")
    wanted = {swap_inst_id(symbol), xstock_inst_id(symbol)}
    out = []
    for event in events:
        instruments = {str(x.get("instId", "")) for x in event.get("instruments", [])}
        if event.get("underlying") == base or instruments.intersection(wanted):
            out.append(event)
    return out


def fetch_funding_archive_month(symbol: str, year: int, month: int, timeout: int = 30) -> pd.DataFrame:
    """Fetch one completed-month OKX funding-rate archive, or empty when absent.

    Monthly CDN archives retain history beyond the rolling public REST window.
    """
    inst = swap_inst_id(symbol)
    y = int(year)
    m = int(month)
    url = (
        "https://static.okx.com/cdn/okex/traderecords/swaprates/monthly/"
        f"{y}{m:02d}/{inst}-fundingrates-{y}-{m:02d}.zip"
    )
    resp = requests.get(url, timeout=timeout)
    if resp.status_code == 404:
        return pd.DataFrame(columns=["calc_time", "funding_rate"])
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            return pd.DataFrame(columns=["calc_time", "funding_rate"])
        raw = zf.read(names[0])
    df = pd.read_csv(io.BytesIO(raw))
    if not {"funding_time", "funding_rate"}.issubset(df.columns):
        return pd.DataFrame(columns=["calc_time", "funding_rate"])
    return pd.DataFrame({
        "calc_time": pd.to_datetime(df["funding_time"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None),
        "funding_rate": pd.to_numeric(df["funding_rate"], errors="coerce"),
    }).dropna().drop_duplicates("calc_time").sort_values("calc_time").reset_index(drop=True)


def fetch_premium_history(symbol: str, limit: int = 100,
                          after_ms: int | None = None, before_ms: int | None = None) -> pd.DataFrame:
    """Fetch one newest-first page of OKX premium-index history, ascending by time."""
    params = {"instId": swap_inst_id(symbol), "limit": str(int(limit))}
    if after_ms is not None:
        params["after"] = str(int(after_ms))
    if before_ms is not None:
        params["before"] = str(int(before_ms))
    rows = _get_json("/api/v5/public/premium-history", params)
    parsed = [{
        "calc_time": pd.to_datetime(int(row["ts"]), unit="ms"),
        "premium": float(row["premium"]),
    } for row in rows]
    df = pd.DataFrame(parsed)
    if not len(df):
        return pd.DataFrame(columns=["calc_time", "premium"])
    return df.drop_duplicates("calc_time").sort_values("calc_time").reset_index(drop=True)


def fetch_premium_history_since(symbol: str, start: str | pd.Timestamp,
                                limit: int = 100, pause_secs: float = 0.12,
                                max_pages: int = 5000) -> pd.DataFrame:
    """Backward-paginate minute-scale premium history to `start`."""
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    cursor = None
    pages = []
    for _ in range(max(1, int(max_pages))):
        page = fetch_premium_history(symbol, limit=limit, after_ms=cursor)
        if not len(page):
            break
        pages.append(page)
        oldest = pd.Timestamp(page["calc_time"].iloc[0])
        if oldest <= start_ts or len(page) < limit:
            break
        cursor = int(oldest.value // 1_000_000)
        time.sleep(max(0.0, float(pause_secs)))
    if not pages:
        return pd.DataFrame(columns=["calc_time", "premium"])
    df = pd.concat(pages, ignore_index=True)
    df = df[df["calc_time"] >= start_ts]
    return df.drop_duplicates("calc_time", keep="last").sort_values("calc_time").reset_index(drop=True)


def reconstruct_weighted_funding_rates(premium: pd.DataFrame, *, interval_hours: int = 8,
                                       interest_rate: float = 0.0,
                                       clamp_rate: float = 0.0005) -> pd.DataFrame:
    """Reconstruct OKX current-period funding forecasts from minute premiums.

    OKX uses a linearly weighted moving average over the trailing settlement
    interval, then applies the interest-rate clamp. Rows are first normalized to
    a one-minute grid and small sampling gaps are forward-filled. Output times are conservative right edges so a forecast is never timestamped before its newest input minute can be public; `coverage`
    reports the fraction of real observations in each trailing window.
    """
    if not len(premium):
        return pd.DataFrame(columns=["calc_time", "weighted_premium", "funding_rate", "coverage"])
    minute = pd.to_datetime(premium["calc_time"]).dt.floor("min")
    raw = pd.Series(
        pd.to_numeric(premium["premium"], errors="coerce").to_numpy(dtype=np.float64),
        index=minute,
    ).groupby(level=0).last().sort_index()
    full_index = pd.date_range(raw.index.min(), raw.index.max(), freq="min")
    observed = raw.reindex(full_index)
    x = observed.ffill().to_numpy(dtype=np.float64)
    valid = observed.notna().astype(float).to_numpy()
    n = max(1, int(round(float(interval_hours) * 60.0)))
    weights = np.arange(1, n + 1, dtype=np.float64)
    denom = weights.sum()
    weighted = np.full(len(x), np.nan, dtype=np.float64)
    coverage = np.zeros(len(x), dtype=np.float64)
    if len(x) >= n:
        weighted[n - 1:] = np.correlate(x, weights, mode="valid") / denom
        coverage[n - 1:] = np.convolve(valid, np.ones(n), mode="valid") / float(n)
    adj = np.clip(float(interest_rate) - weighted, -float(clamp_rate), float(clamp_rate))
    funding = weighted + adj
    return pd.DataFrame({
        "calc_time": full_index + pd.Timedelta(minutes=1),
        "weighted_premium": weighted,
        "funding_rate": funding,
        "coverage": coverage,
    }).dropna(subset=["weighted_premium"]).reset_index(drop=True)


def fetch_funding_rate_snapshot(symbol: str) -> dict:
    """Fetch current/upcoming public funding-rate fields for one swap."""
    rows = _get_json("/api/v5/public/funding-rate", {"instId": swap_inst_id(symbol)})
    return rows[0] if rows else {}


def fetch_open_interest(symbol: str) -> dict:
    """Fetch current public open interest for one USDT-margined swap."""
    rows = _get_json("/api/v5/public/open-interest", {
        "instType": "SWAP", "instId": swap_inst_id(symbol),
    })
    return rows[0] if rows else {}


def fetch_long_short_account_ratio(symbol: str, period: str = "5m") -> dict:
    """Fetch the newest public long/short account ratio for the base coin."""
    base = symbol.upper().removesuffix("USDT")
    rows = _get_json("/api/v5/rubik/stat/contracts/long-short-account-ratio", {
        "ccy": base, "period": period,
    })
    if not rows:
        return {}
    ts, ratio = rows[0][:2]
    return {"ts": int(ts), "long_short_ratio": float(ratio)}


def fetch_liquidation_orders(symbol: str, limit: int = 20) -> list[dict]:
    """Fetch recent filled public liquidation-order groups for one swap family."""
    base = symbol.upper().removesuffix("USDT")
    return _get_json("/api/v5/public/liquidation-orders", {
        "instType": "SWAP", "instFamily": f"{base}-USDT",
        "state": "filled", "limit": str(int(limit)),
    })


def estimate_book_cost(book: dict, side: str, target_notional: float,
                       contract_value: float) -> dict:
    """Estimate immediate crossing cost relative to mid from displayed depth.

    `sz` in OKX derivative books is contracts. For linear swaps, contract value
    is denominated in the base asset, so level notional is price * contracts *
    contract_value. The estimate excludes exchange fees, queue/adverse-selection
    effects, latency, and depth beyond the returned snapshot.
    """
    target_notional = float(target_notional)
    if target_notional <= 0.0:
        return {"cost_bps": 0.0, "filled_notional": 0.0, "complete": True}
    bids = [(float(x[0]), float(x[1])) for x in book.get("bids", [])]
    asks = [(float(x[0]), float(x[1])) for x in book.get("asks", [])]
    if not bids or not asks:
        raise ValueError("empty order-book side")
    best_bid, best_ask = bids[0][0], asks[0][0]
    mid = (best_bid + best_ask) / 2.0
    levels = asks if side == "buy" else bids
    remaining = target_notional
    quote_filled = 0.0
    base_quantity = 0.0
    filled = 0.0
    for price, contracts in levels:
        level_notional = price * contracts * float(contract_value)
        take = min(remaining, level_notional)
        if take > 0.0:
            quote_filled += take
            base_quantity += take / price
            filled += take
            remaining -= take
        if remaining <= 1e-9:
            break
    complete = remaining <= max(1e-9, target_notional * 1e-9)
    if filled <= 0.0:
        raise ValueError("no displayed depth available")
    avg_price = quote_filled / base_quantity
    if side == "buy":
        cost_bps = (avg_price / mid - 1.0) * 10_000.0
    elif side == "sell":
        cost_bps = (1.0 - avg_price / mid) * 10_000.0
    else:
        raise ValueError("side must be buy or sell")
    return {
        "cost_bps": float(max(cost_bps, 0.0)),
        "avg_price": float(avg_price),
        "mid": float(mid),
        "spread_bps": float((best_ask / best_bid - 1.0) * 10_000.0),
        "filled_notional": float(filled),
        "complete": bool(complete),
        "unfilled_notional": float(max(remaining, 0.0)),
    }


def _parse_confirmed_klines(rows: list[list]) -> pd.DataFrame:
    parsed = []
    for row in rows:
        # ts, open, high, low, close, volume, volume_ccy, volume_quote, confirm
        if len(row) < 9 or str(row[8]) != "1":
            continue
        parsed.append({
            "date": pd.to_datetime(int(row[0]), unit="ms"),
            "open": float(row[1]),
            "high": float(row[2]),
            "low": float(row[3]),
            "close": float(row[4]),
            "volume": float(row[5]),
            "volume_quote": float(row[7]),
        })
    df = pd.DataFrame(parsed)
    if not len(df):
        return df.set_index(pd.DatetimeIndex([], name="date"))
    return df.drop_duplicates("date").sort_values("date").set_index("date")


def fetch_okx_klines_inst(inst_id: str, bar: str = "4H", limit: int = 300,
                          adjust: str | None = None, after_ms: int | None = None) -> pd.DataFrame:
    """Fetch confirmed OKX candles for any public instrument id, ascending by open time."""
    params = {"instId": inst_id, "bar": bar, "limit": str(limit)}
    if adjust is not None:
        params["adjust"] = str(adjust)
    if after_ms is not None:
        params["after"] = str(int(after_ms))
    return _parse_confirmed_klines(_get_json("/api/v5/market/history-candles", params))


def fetch_swap_klines(symbol: str, bar: str = "4H", limit: int = 300,
                        adjust: str | None = None, after_ms: int | None = None) -> pd.DataFrame:
    """Fetch recent confirmed OKX perpetual-swap candles, ascending by open time.

    Equity-style perpetuals can use `adjust="forward"` so split/rebase-adjusted
    prices and contract quantities remain economically comparable across the
    event. Quote volume is left in transacted dollars by the exchange.
    """
    return fetch_okx_klines_inst(
        swap_inst_id(symbol), bar=bar, limit=limit, adjust=adjust, after_ms=after_ms
    )


def fetch_xstock_klines(symbol: str, bar: str = "4H", limit: int = 300,
                        adjust: str | None = None, after_ms: int | None = None) -> pd.DataFrame:
    """Fetch confirmed tokenized-stock spot candles for a Binance-style symbol."""
    return fetch_okx_klines_inst(
        xstock_inst_id(symbol), bar=bar, limit=limit, adjust=adjust, after_ms=after_ms
    )


def fetch_swap_klines_before(symbol: str, before_ms: int, start: str | pd.Timestamp,
                             bar: str = "4H", limit: int = 300,
                             pause_secs: float = 0.06, adjust: str | None = None,
                             max_pages: int = 100) -> pd.DataFrame:
    """Backward-paginate confirmed candles strictly before `before_ms` to `start`."""
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    cursor = int(before_ms)
    pages = []
    for _ in range(max(1, int(max_pages))):
        page = fetch_swap_klines(
            symbol, bar=bar, limit=limit, adjust=adjust, after_ms=cursor
        )
        if not len(page):
            break
        pages.append(page)
        oldest = pd.Timestamp(page.index.min())
        if oldest <= start_ts or len(page) < limit:
            break
        cursor = int(oldest.value // 1_000_000)
        time.sleep(max(0.0, float(pause_secs)))
    if not pages:
        return pd.DataFrame().set_index(pd.DatetimeIndex([], name="date"))
    df = pd.concat(pages)
    df = df[df.index >= start_ts]
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_swap_klines_since(symbol: str, start: str | pd.Timestamp, bar: str = "4H",
                            limit: int = 300, pause_secs: float = 0.06,
                            adjust: str | None = None) -> pd.DataFrame:
    """Fetch confirmed candles from `start` through the latest public page."""
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    latest = fetch_swap_klines(symbol, bar=bar, limit=limit, adjust=adjust)
    if not len(latest):
        return latest
    oldest = pd.Timestamp(latest.index.min())
    pieces = [latest]
    if oldest > start_ts:
        pieces.append(fetch_swap_klines_before(
            symbol, int(oldest.value // 1_000_000), start_ts,
            bar=bar, limit=limit, pause_secs=pause_secs, adjust=adjust,
        ))
    df = pd.concat(pieces)
    df = df[df.index >= start_ts]
    return df[~df.index.duplicated(keep="last")].sort_index()


def _parse_funding_rows(rows: list[dict]) -> pd.DataFrame:
    parsed = []
    for row in rows:
        rate = row.get("realizedRate") or row.get("fundingRate")
        if rate in (None, ""):
            continue
        parsed.append({
            "calc_time": pd.to_datetime(int(row["fundingTime"]), unit="ms"),
            "last_funding_rate": float(rate),
        })
    df = pd.DataFrame(parsed)
    if not len(df):
        return pd.DataFrame(columns=["calc_time", "last_funding_rate"])
    return df.drop_duplicates("calc_time").sort_values("calc_time").reset_index(drop=True)


def fetch_funding_history(symbol: str, limit: int = 100,
                          after_ms: int | None = None) -> pd.DataFrame:
    """Fetch one page of realized OKX funding events, ascending by time.

    OKX orders this endpoint newest-first. Passing `after_ms` asks for events
    older than that millisecond timestamp, which enables backward pagination.
    """
    params = {"instId": swap_inst_id(symbol), "limit": str(limit)}
    if after_ms is not None:
        params["after"] = str(int(after_ms))
    rows = _get_json("/api/v5/public/funding-rate-history", params)
    return _parse_funding_rows(rows)


def fetch_funding_history_since(symbol: str, start: str | pd.Timestamp,
                                limit: int = 100, pause_secs: float = 0.06) -> pd.DataFrame:
    """Backward-paginate realized OKX funding events to `start`."""
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    cursor = None
    pages = []
    while True:
        page = fetch_funding_history(symbol, limit=limit, after_ms=cursor)
        if not len(page):
            break
        pages.append(page)
        oldest = page.iloc[0]["calc_time"]
        if oldest <= start_ts or len(page) < limit:
            break
        cursor = int(oldest.value // 1_000_000)
        time.sleep(max(0.0, float(pause_secs)))
    if not pages:
        return pd.DataFrame(columns=["calc_time", "last_funding_rate"])
    df = pd.concat(pages, ignore_index=True)
    df = df[df["calc_time"] >= start_ts]
    return df.drop_duplicates("calc_time", keep="last").sort_values("calc_time").reset_index(drop=True)


def okx_klines_cache_path(symbol: str, cache_dir: Path | str, bar: str = "4H",
                         adjust: str | None = None) -> Path:
    suffix = f"_{str(adjust).lower()}" if adjust is not None else ""
    return Path(cache_dir) / f"{symbol.lower()}_{bar.lower()}{suffix}.csv"


def _adjusted_history_stale(old: pd.DataFrame, fresh: pd.DataFrame) -> bool:
    """Whether revised adjusted candles disagree on overlapping timestamps."""
    common = old.index.intersection(fresh.index)
    if not len(common) or "close" not in old or "close" not in fresh:
        return False
    before = pd.to_numeric(old.loc[common, "close"], errors="coerce").to_numpy(dtype=float)
    after = pd.to_numeric(fresh.loc[common, "close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(before) & np.isfinite(after) & (np.abs(before) > 1e-12)
    if not np.any(valid):
        return False
    return bool(np.max(np.abs(after[valid] / before[valid] - 1.0)) > 1e-9)


def update_okx_klines_cache(symbol: str, cache_dir: Path | str, bar: str = "4H",
                            limit: int = 300, pause_secs: float = 0.06,
                            adjust: str | None = None,
                            start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Merge confirmed candles into a persistent CSV cache, optionally backfilled to `start`."""
    path = okx_klines_cache_path(symbol, cache_dir, bar=bar, adjust=adjust)
    if start is not None and not path.exists():
        fresh = fetch_swap_klines_since(
            symbol, start, bar=bar, limit=limit, pause_secs=pause_secs, adjust=adjust
        )
    else:
        fresh = fetch_swap_klines(symbol, bar=bar, limit=limit, adjust=adjust)
    time.sleep(max(0.0, float(pause_secs)))
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        if adjust is not None and len(old) and _adjusted_history_stale(old, fresh):
            # Equity-perp corporate actions can rewrite the historical adjusted
            # price scale. Keeping pre-revision rows would splice two different
            # scales and fabricate a jump, so refresh the whole cached span.
            fresh = fetch_swap_klines_since(
                symbol, pd.Timestamp(old.index.min()), bar=bar, limit=limit,
                pause_secs=pause_secs, adjust=adjust,
            )
        else:
            if start is not None and len(old):
                start_ts = pd.Timestamp(start)
                if start_ts.tzinfo is not None:
                    start_ts = start_ts.tz_convert("UTC").tz_localize(None)
                oldest = pd.Timestamp(old.index.min())
                if oldest > start_ts:
                    older = fetch_swap_klines_before(
                        symbol, int(oldest.value // 1_000_000), start_ts,
                        bar=bar, limit=limit, pause_secs=pause_secs, adjust=adjust,
                    )
                    old = pd.concat([old, older])
            fresh = pd.concat([old, fresh])
        fresh = fresh[~fresh.index.duplicated(keep="last")].sort_index()
    if not len(fresh):
        raise ValueError(f"no confirmed OKX klines for {symbol}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(path)
    return fresh


def fetch_xstock_klines_before(symbol: str, before_ms: int, start: str | pd.Timestamp,
                               bar: str = "4H", limit: int = 300,
                               pause_secs: float = 0.06, adjust: str | None = None,
                               max_pages: int = 100) -> pd.DataFrame:
    """Backward-paginate confirmed xstock candles strictly before `before_ms`."""
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    cursor = int(before_ms)
    pages = []
    for _ in range(max(1, int(max_pages))):
        page = fetch_xstock_klines(
            symbol, bar=bar, limit=limit, adjust=adjust, after_ms=cursor
        )
        if not len(page):
            break
        pages.append(page)
        oldest = pd.Timestamp(page.index.min())
        if oldest <= start_ts or len(page) < limit:
            break
        cursor = int(oldest.value // 1_000_000)
        time.sleep(max(0.0, float(pause_secs)))
    if not pages:
        return pd.DataFrame().set_index(pd.DatetimeIndex([], name="date"))
    df = pd.concat(pages)
    df = df[df.index >= start_ts]
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_xstock_klines_since(symbol: str, start: str | pd.Timestamp, bar: str = "4H",
                              limit: int = 300, pause_secs: float = 0.06,
                              adjust: str | None = None) -> pd.DataFrame:
    """Fetch confirmed xstock candles from `start` through the latest page."""
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    latest = fetch_xstock_klines(symbol, bar=bar, limit=limit, adjust=adjust)
    if not len(latest):
        return latest
    oldest = pd.Timestamp(latest.index.min())
    pieces = [latest]
    if oldest > start_ts:
        pieces.append(fetch_xstock_klines_before(
            symbol, int(oldest.value // 1_000_000), start_ts,
            bar=bar, limit=limit, pause_secs=pause_secs, adjust=adjust,
        ))
    df = pd.concat(pieces)
    df = df[df.index >= start_ts]
    return df[~df.index.duplicated(keep="last")].sort_index()


def xstock_klines_cache_path(symbol: str, cache_dir: Path | str, bar: str = "4H",
                              adjust: str | None = None) -> Path:
    suffix = f"_{str(adjust).lower()}" if adjust is not None else ""
    return Path(cache_dir) / f"x{symbol.lower()}_{bar.lower()}{suffix}.csv"


def update_xstock_klines_cache(symbol: str, cache_dir: Path | str, bar: str = "4H",
                               limit: int = 300, pause_secs: float = 0.06,
                               adjust: str | None = None,
                               start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Merge confirmed xstock spot candles into a persistent CSV cache."""
    path = xstock_klines_cache_path(symbol, cache_dir, bar=bar, adjust=adjust)
    if start is not None and not path.exists():
        fresh = fetch_xstock_klines_since(
            symbol, start, bar=bar, limit=limit, pause_secs=pause_secs, adjust=adjust
        )
    else:
        fresh = fetch_xstock_klines(symbol, bar=bar, limit=limit, adjust=adjust)
    time.sleep(max(0.0, float(pause_secs)))
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        if adjust is not None and len(old) and _adjusted_history_stale(old, fresh):
            fresh = fetch_xstock_klines_since(
                symbol, pd.Timestamp(old.index.min()), bar=bar, limit=limit,
                pause_secs=pause_secs, adjust=adjust,
            )
        else:
            if start is not None and len(old):
                start_ts = pd.Timestamp(start)
                if start_ts.tzinfo is not None:
                    start_ts = start_ts.tz_convert("UTC").tz_localize(None)
                oldest = pd.Timestamp(old.index.min())
                if oldest > start_ts:
                    older = fetch_xstock_klines_before(
                        symbol, int(oldest.value // 1_000_000), start_ts,
                        bar=bar, limit=limit, pause_secs=pause_secs, adjust=adjust,
                    )
                    old = pd.concat([old, older])
            fresh = pd.concat([old, fresh])
        fresh = fresh[~fresh.index.duplicated(keep="last")].sort_index()
    if not len(fresh):
        raise ValueError(f"no confirmed OKX xstock klines for {symbol}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(path)
    return fresh



def update_okx_funding_cache(symbol: str, cache_dir: Path | str,
                             limit: int = 100, pause_secs: float = 0.06,
                             min_events: int = 1,
                             backfill_start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Merge realized funding events into a persistent local CSV cache.

    When `min_events` is not satisfied, backward pagination extends the short
    default REST page instead of silently returning an insufficient history.
    """
    path = Path(cache_dir) / f"{symbol.lower()}_funding.csv"
    fresh = fetch_funding_history(symbol, limit=limit)
    time.sleep(max(0.0, float(pause_secs)))
    if not path.exists() and len(fresh) < int(min_events) and backfill_start is not None:
        fresh = pd.concat([
            fresh,
            fetch_funding_history_since(
                symbol, backfill_start, limit=limit, pause_secs=pause_secs
            ),
        ], ignore_index=True).drop_duplicates("calc_time").sort_values("calc_time")
    if path.exists():
        old = pd.read_csv(path, parse_dates=["calc_time"])
        if len(old) and len(fresh):
            newest_old = pd.Timestamp(old["calc_time"].max())
            oldest_new = pd.Timestamp(fresh["calc_time"].min())
            if oldest_new > newest_old:
                # The default funding-history page is short. After a long
                # pause it may not overlap the persistent cache, so paginate
                # backward rather than silently treating the gap as zero-rate
                # settlements in downstream alignment.
                backfill = fetch_funding_history_since(
                    symbol, newest_old, limit=limit, pause_secs=pause_secs
                )
                fresh = pd.concat([fresh, backfill], ignore_index=True)
        fresh = pd.concat([old, fresh], ignore_index=True)
        fresh = fresh.drop_duplicates("calc_time", keep="last").sort_values("calc_time")
    if len(fresh) < int(min_events) and backfill_start is not None:
        fresh = pd.concat([
            fresh,
            fetch_funding_history_since(
                symbol, backfill_start, limit=limit, pause_secs=pause_secs
            ),
        ], ignore_index=True).drop_duplicates("calc_time").sort_values("calc_time")
    if not len(fresh):
        raise ValueError(f"no OKX funding history for {symbol}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(path, index=False)
    return fresh.reset_index(drop=True)
