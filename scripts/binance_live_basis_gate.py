"""Causal live spot/perp basis features for same-venue carry entry timing."""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd


def stream_paths_for_window(directory: Path, prefix: str, start_ms: int, end_ms: int) -> list[Path]:
    """Existing hourly stream files overlapping a causal millisecond window."""
    if not directory.exists():
        return []
    first = pd.to_datetime(int(start_ms), unit="ms", utc=True).floor("h")
    last = pd.to_datetime(int(end_ms), unit="ms", utc=True).floor("h")
    paths = []
    for ts in pd.date_range(first, last, freq="h"):
        path = directory / f"{prefix}_{ts.strftime('%Y%m%d_%H')}.jsonl"
        if path.exists():
            paths.append(path)
    return paths


def load_live_basis_quotes(root: Path, symbols: list[str], end_ms: int, lookback_ms: int) -> dict[str, dict[str, list[dict]]]:
    """Load recent receive-time spot/perp top-of-book rows from raw captures."""
    end_ms = int(end_ms)
    start_ms = end_ms - int(lookback_ms) - 5 * 60_000
    futures_paths = stream_paths_for_window(root / "binance_execution_stream", "binance_execution_stream", start_ms, end_ms)
    spot_paths = stream_paths_for_window(root / "binance_spot_execution_stream", "binance_spot_execution_stream", start_ms, end_ms)
    wanted = {str(symbol).upper() for symbol in symbols}
    out = {symbol: {"spot": [], "perp": []} for symbol in wanted}

    for path in futures_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if "bookTicker" not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") != "bookTicker":
                    continue
                raw_symbol = str(row.get("symbol") or "")
                base = raw_symbol[:-4] if raw_symbol.endswith("USDT") else raw_symbol
                if base not in wanted:
                    continue
                data = row.get("data") or {}
                try:
                    ms = int(float(row.get("recv_unix")) * 1000.0)
                    quote = {
                        "ms": ms,
                        "bid": float(data["b"]),
                        "ask": float(data["a"]),
                        "bid_qty": float(data.get("B") or 0.0),
                        "ask_qty": float(data.get("A") or 0.0),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                if start_ms <= ms <= end_ms:
                    out[base]["perp"].append(quote)

    for path in spot_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if "spot_book_ticker" not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") != "spot_book_ticker":
                    continue
                try:
                    ms = int(row.get("recv_ms"))
                except (TypeError, ValueError):
                    continue
                if not (start_ms <= ms <= end_ms):
                    continue
                for base in wanted:
                    data = (row.get("symbols") or {}).get(base)
                    if not data:
                        continue
                    try:
                        out[base]["spot"].append({
                            "ms": ms,
                            "bid": float(data["bid"]),
                            "ask": float(data["ask"]),
                            "bid_qty": float(data.get("bid_qty") or 0.0),
                            "ask_qty": float(data.get("ask_qty") or 0.0),
                        })
                    except (KeyError, TypeError, ValueError):
                        continue

    for rows in out.values():
        rows["spot"].sort(key=lambda row: row["ms"])
        rows["perp"].sort(key=lambda row: row["ms"])
    return out


def latest_at_or_before(rows: list[dict], target_ms: int) -> dict | None:
    times = [int(row["ms"]) for row in rows]
    pos = bisect_right(times, int(target_ms)) - 1
    return rows[pos] if pos >= 0 else None


def synchronized_quote_at(spots: list[dict], perps: list[dict], target_ms: int, max_age_ms: int = 2_000) -> dict | None:
    """Latest causal quote state only when both venue updates are fresh."""
    spot = latest_at_or_before(spots, target_ms)
    perp = latest_at_or_before(perps, target_ms)
    if spot is None or perp is None:
        return None
    target_ms = int(target_ms)
    spot_age = target_ms - int(spot["ms"])
    perp_age = target_ms - int(perp["ms"])
    gap = abs(int(spot["ms"]) - int(perp["ms"]))
    if spot_age < 0 or perp_age < 0 or spot_age > max_age_ms or perp_age > max_age_ms or gap > max_age_ms:
        return None
    if float(spot["bid"]) <= 0.0 or float(spot["ask"]) <= 0.0 or float(perp["bid"]) <= 0.0 or float(perp["ask"]) <= 0.0:
        return None
    spot_mid = (float(spot["bid"]) + float(spot["ask"])) / 2.0
    perp_mid = (float(perp["bid"]) + float(perp["ask"])) / 2.0
    return {
        "target_ms": target_ms,
        "spot_ms": int(spot["ms"]),
        "perp_ms": int(perp["ms"]),
        "spot_age_ms": int(spot_age),
        "perp_age_ms": int(perp_age),
        "quote_gap_ms": int(gap),
        "spot_bid": float(spot["bid"]),
        "spot_ask": float(spot["ask"]),
        "perp_bid": float(perp["bid"]),
        "perp_ask": float(perp["ask"]),
        "mid_basis_bps": (perp_mid / spot_mid - 1.0) * 10_000.0,
        "entry_basis_bps": (float(perp["bid"]) / float(spot["ask"]) - 1.0) * 10_000.0,
        "exit_basis_bps": (float(perp["ask"]) / float(spot["bid"]) - 1.0) * 10_000.0,
    }


def evaluate_basis_gate(
    quotes: dict[str, dict[str, list[dict]]],
    symbols: list[str],
    asof_ms: int,
    *,
    lookback_ms: int = 3_600_000,
    step_ms: int = 60_000,
    min_points: int = 20,
    min_increment_bps: float = 0.25,
    max_age_ms: int = 2_000,
) -> dict:
    """Fail-closed entry gate: current positive basis must exceed trailing median.

    This is a fixed pre-trade timing rule, not a fitted ML model. It is intended to
    be frozen forward beside the funding-only portfolio so incremental value is
    measured causally rather than assumed from in-sample mean reversion.
    """
    asof_ms = int(asof_ms)
    rows = {}
    for raw_symbol in symbols:
        symbol = str(raw_symbol).upper()
        pair = quotes.get(symbol) or {"spot": [], "perp": []}
        current = synchronized_quote_at(pair["spot"], pair["perp"], asof_ms, max_age_ms=max_age_ms)
        trailing = []
        first = asof_ms - int(lookback_ms)
        last = asof_ms - int(step_ms)
        for target in range(first, last + 1, int(step_ms)):
            quote = synchronized_quote_at(pair["spot"], pair["perp"], target, max_age_ms=max_age_ms)
            if quote is not None:
                trailing.append(quote["mid_basis_bps"])
        item = {
            "spot_rows": len(pair["spot"]),
            "perp_rows": len(pair["perp"]),
            "trailing_points": len(trailing),
            "lookback_minutes": int(lookback_ms / 60_000),
            "min_increment_bps": float(min_increment_bps),
            "pass": False,
        }
        if current is not None:
            item.update({
                "current_mid_basis_bps": float(current["mid_basis_bps"]),
                "current_entry_basis_bps": float(current["entry_basis_bps"]),
                "current_exit_basis_bps": float(current["exit_basis_bps"]),
                "current_spot_age_ms": int(current["spot_age_ms"]),
                "current_perp_age_ms": int(current["perp_age_ms"]),
                "current_quote_gap_ms": int(current["quote_gap_ms"]),
            })
        if len(trailing) >= int(min_points):
            median = float(np.median(trailing))
            mad = float(np.median(np.abs(np.asarray(trailing) - median)))
            item["trailing_median_mid_basis_bps"] = median
            item["trailing_mad_bps"] = mad
            item["current_minus_trailing_median_bps"] = None if current is None else float(current["mid_basis_bps"] - median)
        if current is None:
            item["reason"] = "no synchronized fresh live quotes"
        elif len(trailing) < int(min_points):
            item["reason"] = "insufficient trailing synchronized basis points"
        elif float(current["entry_basis_bps"]) <= 0.0:
            item["reason"] = "executable entry basis is not positive"
        elif float(current["mid_basis_bps"]) < float(item["trailing_median_mid_basis_bps"]) + float(min_increment_bps):
            item["reason"] = "current basis not sufficiently above trailing median"
        else:
            item["pass"] = True
            item["reason"] = "pass"
        rows[symbol] = item
    return {
        "rule": "long-bStock/short-perp entries require positive executable basis and current mid basis at least 0.25bp above the trailing 1h synchronized median; missing evidence fails closed",
        "asof_ms": asof_ms,
        "asof_utc": str(pd.to_datetime(asof_ms, unit="ms", utc=True)),
        "symbols": rows,
    }
