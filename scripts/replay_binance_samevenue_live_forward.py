"""Replay frozen Binance same-venue decisions against live public spot/perp tape.

This is intentionally a research-only shadow evaluator. It uses executable
top-of-book quotes (spot ask/perp bid at entry, spot bid/perp ask at the mark)
rather than midpoint PnL, and labels funding settlement rates as stream proxies
until public archives provide official rows.
"""
from __future__ import annotations

import argparse
import glob
from bisect import bisect_left, bisect_right
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE_TAKER_ROUNDTRIP_BPS = 28.0
FINANCING_ANNUAL_RATE = 0.035


def expand_paths(values: list[str]) -> list[Path]:
    out = []
    for value in values:
        matches = sorted(glob.glob(value))
        out.extend(Path(item) for item in (matches or [value]))
    return [path for path in out if path.exists()]


def load_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def decision_symbols(decisions: list[dict]) -> list[str]:
    return sorted({
        str(symbol).upper()
        for decision in decisions
        for portfolio in decision.get("portfolios", {}).values()
        for symbol, weight in (portfolio.get("weights") or {}).items()
        if float(weight) != 0.0
    })


def load_live_tape(futures_paths: list[Path], spot_paths: list[Path], symbols: list[str]) -> dict[str, dict]:
    wanted = set(symbols)
    perp_quotes = {symbol: [] for symbol in symbols}
    mark_rows = {symbol: [] for symbol in symbols}
    book_needle = '"event":"bookTicker"'
    mark_needle = '"event":"markPriceUpdate"'
    for path in futures_paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                is_book = book_needle in line
                is_mark = mark_needle in line
                if not (is_book or is_mark):
                    continue
                if not any(f'"symbol":"{symbol}USDT"' in line for symbol in wanted):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                symbol = str(row.get("symbol", "")).removesuffix("USDT")
                if symbol not in wanted:
                    continue
                data = row.get("data") or {}
                try:
                    recv_ms = int(float(row.get("recv_unix")) * 1000.0)
                except (TypeError, ValueError):
                    continue
                if row.get("event") == "bookTicker":
                    try:
                        perp_quotes[symbol].append({
                            "ms": recv_ms,
                            "bid": float(data["b"]),
                            "ask": float(data["a"]),
                            "bid_qty": float(data.get("B") or 0.0),
                            "ask_qty": float(data.get("A") or 0.0),
                        })
                    except (KeyError, TypeError, ValueError):
                        continue
                elif row.get("event") == "markPriceUpdate":
                    try:
                        mark_rows[symbol].append({
                            "ms": recv_ms,
                            "exchange_ms": int(data.get("E") or recv_ms),
                            "mark": float(data["p"]),
                            "index": float(data.get("i") or "nan"),
                            "funding_rate": float(data.get("r") or 0.0),
                            "next_funding_ms": int(data.get("T") or 0),
                        })
                    except (KeyError, TypeError, ValueError):
                        continue
    spot_quotes = {symbol: [] for symbol in symbols}
    for path in spot_paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if "spot_book_ticker" not in line or not any(f'"{symbol}"' in line for symbol in wanted):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                try:
                    recv_ms = int(row.get("recv_ms"))
                except (TypeError, ValueError):
                    continue
                for symbol in wanted:
                    data = (row.get("symbols") or {}).get(symbol)
                    if not data:
                        continue
                    try:
                        spot_quotes[symbol].append({
                            "ms": recv_ms,
                            "bid": float(data["bid"]),
                            "ask": float(data["ask"]),
                            "bid_qty": float(data.get("bid_qty") or 0.0),
                            "ask_qty": float(data.get("ask_qty") or 0.0),
                        })
                    except (KeyError, TypeError, ValueError):
                        continue
    for symbol in symbols:
        perp_quotes[symbol].sort(key=lambda row: row["ms"])
        spot_quotes[symbol].sort(key=lambda row: row["ms"])
        mark_rows[symbol].sort(key=lambda row: row["ms"])
    return {"spot": spot_quotes, "perp": perp_quotes, "marks": mark_rows}


def first_at_or_after(rows: list[dict], target_ms: int) -> dict | None:
    idx = bisect_left(rows, int(target_ms), key=lambda row: int(row["ms"]))
    return rows[idx] if idx < len(rows) else None


def latest_at_or_before(rows: list[dict], target_ms: int) -> dict | None:
    idx = bisect_right(rows, int(target_ms), key=lambda row: int(row["ms"])) - 1
    return rows[idx] if idx >= 0 else None


def expected_funding_settlements(entry_ms: int, end_ms: int, interval_ms: int = 8 * 3_600_000) -> list[int]:
    """UTC-aligned Binance funding settlement grid crossed while a position is open."""
    first = (int(entry_ms) // int(interval_ms) + 1) * int(interval_ms)
    return [int(target) for target in range(int(first), int(end_ms) + 1, int(interval_ms))]


def settlement_proxy_events(marks: list[dict], entry_ms: int, end_ms: int) -> tuple[list[dict], list[int]]:
    """Final pre-settlement stream rate for each settlement crossed while open.

    Settlement times are known from the exchange's regular 8h grid even when a
    quote-only tape lacks mark-price rows. Missing mark evidence must therefore
    be explicit instead of silently becoming zero funding.
    """
    events = []
    missing = []
    observed_targets = {int(row.get("next_funding_ms") or 0) for row in marks if int(row.get("next_funding_ms") or 0) > 0}
    targets = sorted(set(expected_funding_settlements(entry_ms, end_ms)) | observed_targets)
    for target in targets:
        if target <= entry_ms or target > end_ms:
            continue
        targeted = [row for row in marks if int(row.get("next_funding_ms") or 0) == target and int(row.get("exchange_ms") or row["ms"]) < target]
        if not targeted:
            missing.append(target)
            continue
        final = targeted[-1]
        events.append({
            "settlement_ms": int(target),
            "settlement_utc": str(pd.to_datetime(int(target), unit="ms", utc=True)),
            "rate": float(final["funding_rate"]),
            "rate_bps": float(final["funding_rate"]) * 10_000.0,
            "mark": float(final["mark"]),
            "proxy_age_ms": int(target - int(final.get("exchange_ms") or final["ms"])),
            "evidence": "final_pre_settlement_mark_stream_proxy",
        })
    return events, missing


def synchronized_entry_quotes(spots: list[dict], perps: list[dict], target_ms: int, max_age_ms: int = 2_000) -> tuple[dict, dict, int] | None:
    """First post-target time when both venue quote states are fresh.

    Venue tapes can start hours apart. Selecting each venue's first post-target
    row independently can combine a stale hours-old quote on one venue with a
    fresh quote on the other and manufacture a fake basis. Instead, choose the
    first post-target update time at which both venues have a causally prior
    quote state no older than ``max_age_ms``.
    """
    update_times = sorted({
        int(row["ms"])
        for row in itertools.chain(spots, perps)
        if int(row["ms"]) >= int(target_ms)
    })
    for ts in update_times:
        spot = latest_at_or_before(spots, ts)
        perp = latest_at_or_before(perps, ts)
        if spot is None or perp is None:
            continue
        if ts - int(spot["ms"]) <= max_age_ms and ts - int(perp["ms"]) <= max_age_ms:
            return spot, perp, ts
    return None


def synchronized_exit_quotes(spots: list[dict], perps: list[dict], end_ms: int, max_age_ms: int = 2_000) -> tuple[dict, dict, int] | None:
    """Latest pre-end time when both venue quote states are fresh."""
    update_times = sorted({
        int(row["ms"])
        for row in itertools.chain(spots, perps)
        if int(row["ms"]) <= int(end_ms)
    }, reverse=True)
    for ts in update_times:
        spot = latest_at_or_before(spots, ts)
        perp = latest_at_or_before(perps, ts)
        if spot is None or perp is None:
            continue
        if ts - int(spot["ms"]) <= max_age_ms and ts - int(perp["ms"]) <= max_age_ms:
            return spot, perp, ts
    return None


def replay_pair(symbol: str, tape: dict[str, dict], entry_target_ms: int, end_ms: int | None) -> dict:
    spots = tape["spot"].get(symbol, [])
    perps = tape["perp"].get(symbol, [])
    marks = tape["marks"].get(symbol, [])
    entry = synchronized_entry_quotes(spots, perps, entry_target_ms)
    if entry is None:
        return {"symbol": symbol, "error": "no synchronized executable spot/perp quote at or after frozen boundary"}
    entry_spot, entry_perp, entry_ms = entry
    end_ms = int(end_ms or max(spots[-1]["ms"] if spots else 0, perps[-1]["ms"] if perps else 0))
    exit_pair = synchronized_exit_quotes(spots, perps, end_ms)
    if exit_pair is None:
        return {"symbol": symbol, "error": "no synchronized post-entry spot/perp mark"}
    exit_spot, exit_perp, price_end_ms = exit_pair
    if price_end_ms < entry_ms:
        return {"symbol": symbol, "error": "no synchronized post-entry spot/perp mark"}
    spot_ret = float(exit_spot["bid"]) / float(entry_spot["ask"]) - 1.0
    perp_short_ret = 1.0 - float(exit_perp["ask"]) / float(entry_perp["bid"])
    price_ret = spot_ret + perp_short_ret
    funding_events, missing_settlements = settlement_proxy_events(marks, entry_ms, end_ms)
    funding_ret = 0.0
    for event in funding_events:
        # Positive funding is received by the short perpetual. Scale the mark-
        # time notional back to initial entry notional rather than assuming the
        # mark equals the entry price.
        funding_ret += float(event["rate"]) * float(event["mark"]) / float(entry_perp["bid"])
    elapsed_years = max(0.0, (end_ms - entry_ms) / 1000.0) / (365.0 * 24.0 * 3600.0)
    financing_ret = -FINANCING_ANNUAL_RATE * elapsed_years
    gross_ret = price_ret + funding_ret
    net_before_financing = gross_ret - BASE_TAKER_ROUNDTRIP_BPS / 10_000.0
    entry_basis_bps = (float(entry_perp["bid"]) / float(entry_spot["ask"]) - 1.0) * 10_000.0
    exit_basis_bps = (float(exit_perp["ask"]) / float(exit_spot["bid"]) - 1.0) * 10_000.0
    return {
        "symbol": symbol,
        "entry_ms": entry_ms,
        "entry_utc": str(pd.to_datetime(entry_ms, unit="ms", utc=True)),
        "end_ms": int(end_ms),
        "end_utc": str(pd.to_datetime(int(end_ms), unit="ms", utc=True)),
        "price_end_ms": int(price_end_ms),
        "price_end_utc": str(pd.to_datetime(int(price_end_ms), unit="ms", utc=True)),
        "exit_quote_gap_ms": abs(int(exit_spot["ms"]) - int(exit_perp["ms"])),
        "entry_quote_gap_ms": abs(int(entry_spot["ms"]) - int(entry_perp["ms"])),
        "entry_spot_ask": float(entry_spot["ask"]),
        "entry_perp_bid": float(entry_perp["bid"]),
        "exit_spot_bid": float(exit_spot["bid"]),
        "exit_perp_ask": float(exit_perp["ask"]),
        "spot_return_bps": spot_ret * 10_000.0,
        "perp_short_return_bps": perp_short_ret * 10_000.0,
        "price_return_bps": price_ret * 10_000.0,
        "funding_proxy_return_bps": funding_ret * 10_000.0,
        "gross_before_fee_bps": gross_ret * 10_000.0,
        "base_taker_roundtrip_cost_bps": BASE_TAKER_ROUNDTRIP_BPS,
        "net_after_base_taker_before_financing_bps": net_before_financing * 10_000.0,
        "financing_drag_bps": financing_ret * 10_000.0,
        "net_after_base_taker_and_financing_bps": (net_before_financing + financing_ret) * 10_000.0,
        "entry_perp_over_spot_bps": entry_basis_bps,
        "exit_perp_over_spot_bps": exit_basis_bps,
        "basis_compression_bps": entry_basis_bps - exit_basis_bps,
        "funding_events": funding_events,
        "missing_funding_settlements": missing_settlements,
        "quote_note": "executable top-of-book shadow: enter long spot at ask and short perp at bid; mark exit at spot bid and perp ask",
    }


def utc_naive(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts


def executable_target_ms(decision: dict) -> int:
    created = utc_naive(decision.get("created_utc") or decision.get("decision_boundary"))
    boundary = utc_naive(decision.get("decision_boundary") or decision.get("created_utc"))
    target = max(created, boundary)
    return int(target.value / 1_000_000)


def replay_decision(decision: dict, tape: dict[str, dict], end_ms: int | None = None) -> dict:
    target_ms = executable_target_ms(decision)
    portfolios = {}
    for name, spec in (decision.get("portfolios") or {}).items():
        weights = spec.get("weights") or {}
        pair_rows = []
        total = {"price": 0.0, "funding": 0.0, "gross": 0.0, "net": 0.0, "financing": 0.0}
        errors = {}
        for symbol, weight in sorted(weights.items()):
            weight = float(weight)
            if weight == 0.0:
                continue
            row = replay_pair(str(symbol).upper(), tape, target_ms, end_ms)
            if "error" in row:
                errors[symbol] = row["error"]
                continue
            pair_rows.append({**row, "weight": weight})
            total["price"] += weight * row["price_return_bps"]
            total["funding"] += weight * row["funding_proxy_return_bps"]
            total["gross"] += weight * row["gross_before_fee_bps"]
            total["net"] += weight * row["net_after_base_taker_before_financing_bps"]
            total["financing"] += weight * row["financing_drag_bps"]
        portfolios[name] = {
            "pairs": pair_rows,
            "errors": errors,
            "complete": not errors and not any(row.get("missing_funding_settlements") for row in pair_rows),
            "funding_complete": not any(row.get("missing_funding_settlements") for row in pair_rows),
            "weighted_price_bps": total["price"],
            "weighted_funding_proxy_bps": total["funding"],
            "weighted_gross_before_fee_bps": total["gross"],
            "weighted_net_after_base_taker_before_financing_bps": total["net"],
            "weighted_financing_drag_bps": total["financing"],
            "weighted_net_after_base_taker_and_financing_bps": total["net"] + total["financing"],
        }
    return {
        "decision_boundary": decision.get("decision_boundary"),
        "decision_created_utc": decision.get("created_utc"),
        "experiment": decision.get("experiment"),
        "executable_target_utc": str(pd.to_datetime(target_ms, unit="ms", utc=True)),
        "portfolios": portfolios,
    }


def run_replay(decision_path: Path, futures_paths: list[Path], spot_paths: list[Path], end_ms: int | None = None) -> dict:
    decisions = load_decisions(decision_path)
    if not decisions:
        raise RuntimeError(f"no decisions in {decision_path}")
    symbols = decision_symbols(decisions)
    tape = load_live_tape(futures_paths, spot_paths, symbols)
    replays = [replay_decision(decision, tape, end_ms) for decision in decisions]
    return {
        "event_type": "binance_samevenue_live_forward_replay",
        "research_only": True,
        "live_trading_authorized": False,
        "symbols": symbols,
        "funding_note": "funding events use final pre-settlement mark-price stream rates as proxies until official public archives catch up",
        "cost_note": "gross executable-quote results embed visible top-of-book spread but not depth impact; net columns conservatively subtract the full 28bp base taker round trip even though positions remain open",
        "decision_replays": replays,
        "ts": pd.Timestamp.utcnow().isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--futures-paths", nargs="+", required=True)
    parser.add_argument("--spot-paths", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_replay(args.decisions, expand_paths(args.futures_paths), expand_paths(args.spot_paths))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        inputs = {args.decisions.resolve(), *(path.resolve() for path in expand_paths(args.futures_paths)), *(path.resolve() for path in expand_paths(args.spot_paths))}
        if args.out.resolve() in inputs:
            raise ValueError("--out must not overwrite immutable inputs")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
