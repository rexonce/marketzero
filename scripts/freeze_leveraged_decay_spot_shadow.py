"""Freeze a research-only spot-hedged leveraged-decay shadow portfolio."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_decay_perp_paper import PAIRS, hourly_paths, iso_ms, open_text, parse_ms, reverse_lines, row_ms, sweep_notional

SPOT_TAKER_FEE_RATE = 0.001
PERP_TAKER_FEE_RATE = 0.0004
TARGET_LEVERAGED_NOTIONAL_USD = 250.0
QUOTE_MAX_AGE_MS = 10_000
SPOT_DEPTH_MAX_AGE_MS = 35_000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def latest_row(directory: Path, prefix: str, symbol: str, target_ms: int, predicate, max_age_ms: int = QUOTE_MAX_AGE_MS) -> dict | None:
    oldest_needed = int(target_ms) - int(max_age_ms)
    for path in hourly_paths(directory, prefix, target_ms, hours_back=1):
        try:
            if str(path).endswith(".gz"):
                rows = []
                with open_text(path) as handle:
                    for line in handle:
                        try:
                            row = json.loads(line)
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        ms = row_ms(row)
                        if ms is not None and oldest_needed <= ms <= int(target_ms) and row.get("symbol") == symbol and predicate(row):
                            rows.append((ms, row))
                if rows:
                    return max(rows)[1]
                continue
            for line in reverse_lines(path):
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                ms = row_ms(row)
                if ms is None or ms > int(target_ms):
                    continue
                if ms < oldest_needed:
                    break
                if row.get("symbol") == symbol and predicate(row):
                    return row
        except OSError:
            continue
    return None


def latest_spot_depth(directory: Path, symbol: str, target_ms: int, max_age_ms: int = QUOTE_MAX_AGE_MS) -> dict | None:
    return latest_row(directory, "binance_spot_execution_stream", symbol, target_ms, lambda row: row.get("type") == "spot_depth20", max_age_ms=SPOT_DEPTH_MAX_AGE_MS)


def latest_perp_depth(directory: Path, symbol: str, target_ms: int, max_age_ms: int = QUOTE_MAX_AGE_MS) -> dict | None:
    return latest_row(directory, "binance_execution_stream", symbol, target_ms, lambda row: row.get("event") == "depthUpdate", max_age_ms=max_age_ms)


def spot_levels(row: dict) -> dict:
    return {"bids": [[float(p), float(q)] for p, q in row.get("bids") or []], "asks": [[float(p), float(q)] for p, q in row.get("asks") or []]}


def perp_levels(row: dict) -> dict:
    data = row.get("data") or row
    return {"bids": [[float(p), float(q)] for p, q in data.get("b") or data.get("bids") or []], "asks": [[float(p), float(q)] for p, q in data.get("a") or data.get("asks") or []]}


def build_opening(pair: str, leverage: float, perp_row: dict, spot_row: dict) -> dict:
    perp_book = perp_levels(perp_row)
    spot_book = spot_levels(spot_row)
    short_sweep = sweep_notional(perp_book["bids"], TARGET_LEVERAGED_NOTIONAL_USD)
    long_notional = TARGET_LEVERAGED_NOTIONAL_USD * float(leverage)
    spot_sweep = sweep_notional(spot_book["asks"], long_notional)
    if not short_sweep["complete"] or not spot_sweep["complete"]:
        return {"pair": pair, "status": "failed_closed_incomplete_visible_depth", "short_sweep": short_sweep, "spot_sweep": spot_sweep}
    return {
        "pair": pair,
        "status": "frozen",
        "leveraged_symbol": f"{pair}USDT",
        "underlying_base": PAIRS[pair]["underlying"],
        "leverage": float(leverage),
        "leveraged_short_quantity": -float(short_sweep["quantity"]),
        "leveraged_entry_price": float(short_sweep["vwap"]),
        "underlying_spot_quantity": float(spot_sweep["quantity"]),
        "underlying_entry_price": float(spot_sweep["vwap"]),
        "leveraged_entry_fee_usd": TARGET_LEVERAGED_NOTIONAL_USD * PERP_TAKER_FEE_RATE,
        "underlying_entry_fee_usd": long_notional * SPOT_TAKER_FEE_RATE,
        "short_sweep": short_sweep,
        "spot_sweep": spot_sweep,
    }


def freeze(spot_dir: Path, perp_depth_dir: Path, target_ms: int) -> dict:
    openings = []
    missing = []
    for pair, spec in PAIRS.items():
        lev_symbol = f"{pair}USDT"
        underlying = str(spec["underlying"])
        perp_row = latest_perp_depth(perp_depth_dir, lev_symbol, target_ms)
        spot_row = latest_spot_depth(spot_dir, underlying, target_ms)
        if perp_row is None or spot_row is None:
            missing.append({"pair": pair, "missing_perp": perp_row is None, "missing_spot": spot_row is None})
            continue
        openings.append(build_opening(pair, float(spec["leverage"]), perp_row, spot_row))
    payload = {
        "freeze_type": "leveraged_decay_spot_hedged_shadow_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "frozen_utc": iso_ms(target_ms),
        "target_leveraged_notional_usd_per_pair": TARGET_LEVERAGED_NOTIONAL_USD,
        "spot_taker_fee_rate": SPOT_TAKER_FEE_RATE,
        "perp_taker_fee_rate": PERP_TAKER_FEE_RATE,
        "quote_max_age_ms": QUOTE_MAX_AGE_MS,
        "spot_depth_max_age_ms": SPOT_DEPTH_MAX_AGE_MS,
        "policy": "short leveraged perpetual and long leverage-times dollar notional of underlying spot bStock; no rebalancing in v0.1 measurement shadow",
        "openings": openings,
        "missing": missing,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spot-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream"))
    parser.add_argument("--perp-depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--out", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/leveraged_decay_spot_shadow_freeze.jsonl"))
    parser.add_argument("--target-utc")
    args = parser.parse_args()
    target_ms = parse_ms(args.target_utc) if args.target_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    row = freeze(args.spot_dir, args.perp_depth_dir, target_ms)
    append_jsonl(args.out, row)
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
