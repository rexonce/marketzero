"""Append-only forward OKX liquidity/positioning metrics recorder.

This is research infrastructure only. Public snapshots are not a complete tape,
hidden liquidity or queue-position model, and must not be interpreted as a
validated trading signal.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import (
    fetch_funding_rate_snapshot,
    fetch_liquidation_orders,
    fetch_long_short_account_ratio,
    fetch_open_interest,
    fetch_order_book,
    fetch_swap_instrument,
)

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT",
    "DOGEUSDT", "TRXUSDT", "LINKUSDT", "LTCUSDT", "ATOMUSDT", "ETCUSDT",
    "XLMUSDT", "NEOUSDT", "AVAXUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT",
]


def book_depth_notional(levels, mid: float, contract_value: float, limit_bps: float = 10.0) -> float:
    total = 0.0
    for row in levels:
        price, contracts = float(row[0]), float(row[1])
        if abs(price / mid - 1.0) * 10_000.0 <= limit_bps:
            total += price * contracts * float(contract_value)
    return float(total)


def _float_or_none(value) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _optional_metric(errors: dict, name: str, fetch, default):
    try:
        return fetch()
    except Exception as exc:  # noqa: BLE001 - preserve other public metrics in the row
        errors[name] = str(exc)
        return default


def collect_metrics_snapshot(symbols: list[str], instruments: dict | None = None,
                             pause_secs: float = 0.25) -> dict:
    instruments = {} if instruments is None else instruments
    rows = []
    for sym in symbols:
        try:
            if sym not in instruments:
                instruments[sym] = fetch_swap_instrument(sym)
            ctval = float(instruments[sym]["ctVal"])
            book = fetch_order_book(sym, depth=20)
            bid = float(book["bids"][0][0])
            ask = float(book["asks"][0][0])
            mid = (bid + ask) / 2.0
            metric_errors = {}
            funding = _optional_metric(
                metric_errors, "funding", lambda: fetch_funding_rate_snapshot(sym), {}
            )
            oi = _optional_metric(
                metric_errors, "open_interest", lambda: fetch_open_interest(sym), {}
            )
            ls = _optional_metric(
                metric_errors, "long_short_ratio", lambda: fetch_long_short_account_ratio(sym), {}
            )
            liquidations = _optional_metric(
                metric_errors, "liquidations", lambda: fetch_liquidation_orders(sym, limit=20), None
            )
            liq_count = None
            liq_notional = None
            if liquidations is not None:
                liq_count = 0
                liq_notional = 0.0
                for group in liquidations:
                    for detail in group.get("details", []):
                        liq_count += 1
                        px = float(detail.get("bkPx") or mid)
                        liq_notional += float(detail.get("sz") or 0.0) * ctval * px
            row = {
                "symbol": sym,
                "mid": mid,
                "spread_bps": round((ask / bid - 1.0) * 10_000.0, 5),
                "bid_depth_10bps_usdt": round(book_depth_notional(book["bids"], mid, ctval), 2),
                "ask_depth_10bps_usdt": round(book_depth_notional(book["asks"], mid, ctval), 2),
                "next_funding_rate": _float_or_none(funding.get("fundingRate")),
                "funding_time": funding.get("fundingTime"),
                "prev_funding_time": funding.get("prevFundingTime"),
                "next_funding_time": funding.get("nextFundingTime"),
                "funding_premium": _float_or_none(funding.get("premium")),
                "funding_interest_rate": _float_or_none(funding.get("interestRate")),
                "max_funding_rate": _float_or_none(funding.get("maxFundingRate")),
                "min_funding_rate": _float_or_none(funding.get("minFundingRate")),
                "settled_funding_rate": (
                    _float_or_none(funding.get("settFundingRate"))
                    if funding.get("settState") == "settled" else None
                ),
                "settlement_state": funding.get("settState"),
                "oi_usd": _float_or_none(oi.get("oiUsd")),
                "long_short_ratio": _float_or_none(ls.get("long_short_ratio")),
                "liquidation_count": liq_count,
                "liquidation_notional_usdt": (
                    round(liq_notional, 2) if liq_notional is not None else None
                ),
                "book_ts": int(book.get("ts", 0)),
            }
            if metric_errors:
                row["metric_errors"] = metric_errors
            rows.append(row)
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the panel
            rows.append({"symbol": sym, "error": str(exc)})
        time.sleep(max(0.0, float(pause_secs)))
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "caveat": "public point-in-time snapshots only; no hidden liquidity, queue position, or validated alpha",
        "assets": rows,
    }


def append_snapshot(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--out", default="artifacts/okx_metrics_5m.jsonl")
    ap.add_argument("--interval-secs", type=float, default=300.0)
    ap.add_argument("--pause-secs", type=float, default=0.25)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    out = Path(args.out)
    instruments = {}
    while True:
        started = time.time()
        snap = collect_metrics_snapshot(symbols, instruments, pause_secs=args.pause_secs)
        append_snapshot(out, snap)
        print(json.dumps({
            "ts": snap["ts"],
            "n_ok": sum("error" not in row for row in snap["assets"]),
            "out": str(out),
        }), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
