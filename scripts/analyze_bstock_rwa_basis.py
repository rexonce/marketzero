"""Validate Binance CEX spot versus public Web3 RWA reference-price basis.

The public dynamic price is a reference/oracle-like feed when token volume is zero;
this module does not treat it as executable on-chain liquidity.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import statistics
import sys
import re
from datetime import datetime, timezone
from pathlib import Path


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def tape_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.jsonl")) + sorted(directory.glob("*.jsonl.gz"))


def load_rwa_rows(path: Path, symbols: set[str]) -> dict[str, list[dict]]:
    out = {symbol: [] for symbol in symbols}
    if not path.exists():
        return out
    with open_text(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event_type") != "bstock_rwa_public_snapshot":
                continue
            for symbol in symbols:
                dynamic = (row.get("dynamic") or {}).get(symbol) or {}
                ref = dynamic.get("reference_price")
                if ref is None:
                    continue
                out[symbol].append({
                    "ts_ms": int(row["captured_ms"]),
                    "reference_price": float(ref),
                    "token_price": dynamic.get("token_price"),
                    "shares_multiplier": dynamic.get("shares_multiplier"),
                    "token_volume24h": dynamic.get("token_volume24h"),
                    "market_status": (row.get("market_status") or {}).get("marketStatus"),
                    "reason_code": dynamic.get("reason_code"),
                })
    return out


def file_hour_ms(path: Path) -> int | None:
    match = re.search(r"(20\d{6})_(\d{2})\.jsonl(?:\.gz)?$", path.name)
    if not match:
        return None
    try:
        dt = datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H").replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def load_spot_rows(spot_dir: Path, symbols: set[str], start_ms: int | None = None) -> dict[str, list[dict]]:
    out = {symbol: [] for symbol in symbols}
    for path in tape_paths(spot_dir):
        hour_ms = file_hour_ms(path)
        if start_ms is not None and hour_ms is not None and hour_ms + 3_600_000 < int(start_ms):
            continue
        with open_text(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") != "spot_book_ticker":
                    continue
                if start_ms is not None and int(row.get("recv_ms") or 0) < int(start_ms):
                    continue
                for symbol in symbols:
                    quote = (row.get("symbols") or {}).get(symbol)
                    if not quote:
                        continue
                    try:
                        bid = float(quote["bid"])
                        ask = float(quote["ask"])
                        mid = float(quote.get("mid") if quote.get("mid") is not None else (bid + ask) / 2.0)
                        spread_bps = float(quote.get("spread_bps") if quote.get("spread_bps") is not None else (ask / bid - 1.0) * 10_000.0)
                    except (KeyError, TypeError, ValueError, ZeroDivisionError):
                        continue
                    out[symbol].append({
                        "ts_ms": int(row["recv_ms"]),
                        "mid": mid,
                        "bid": bid,
                        "ask": ask,
                        "spread_bps": spread_bps,
                    })
    for rows in out.values():
        rows.sort(key=lambda row: row["ts_ms"])
    return out


def latest_at_or_before(rows: list[dict], times: list[int], ts_ms: int, max_age_ms: int) -> dict | None:
    idx = bisect.bisect_right(times, int(ts_ms)) - 1
    if idx < 0:
        return None
    row = rows[idx]
    if int(ts_ms) - int(row["ts_ms"]) > int(max_age_ms):
        return None
    return row


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p10": ordered[int(0.10 * (len(values) - 1))],
        "p90": ordered[int(0.90 * (len(values) - 1))],
        "mean_abs": statistics.fmean(abs(value) for value in values),
    }


def analyze_symbol(rwa_rows: list[dict], spot_rows: list[dict], horizons_secs: list[int], max_quote_age_ms: int = 3000, max_future_slop_ms: int = 30_000) -> dict:
    spot_times = [row["ts_ms"] for row in spot_rows]
    rwa_times = [row["ts_ms"] for row in rwa_rows]
    observations = []
    for idx, rwa in enumerate(rwa_rows):
        spot = latest_at_or_before(spot_rows, spot_times, rwa["ts_ms"], max_quote_age_ms)
        if spot is None or not rwa.get("reference_price"):
            continue
        basis_bp = (spot["mid"] / float(rwa["reference_price"]) - 1.0) * 10_000.0
        obs = {
            "ts_ms": rwa["ts_ms"],
            "basis_bp": basis_bp,
            "reference_price": rwa["reference_price"],
            "spot_mid": spot["mid"],
            "spot_spread_bps": spot["spread_bps"],
            "market_status": rwa.get("market_status"),
            "token_volume24h": rwa.get("token_volume24h"),
        }
        for horizon in horizons_secs:
            target = int(rwa["ts_ms"]) + int(horizon) * 1000
            future_idx = bisect.bisect_left(rwa_times, target)
            if future_idx >= len(rwa_rows) or rwa_rows[future_idx]["ts_ms"] - target > int(max_future_slop_ms):
                continue
            future_rwa = rwa_rows[future_idx]
            future_spot = latest_at_or_before(spot_rows, spot_times, future_rwa["ts_ms"], max_quote_age_ms)
            if future_spot is None or not future_rwa.get("reference_price"):
                continue
            future_basis = (future_spot["mid"] / float(future_rwa["reference_price"]) - 1.0) * 10_000.0
            obs[f"fwd_basis_change_{horizon}s_bp"] = future_basis - basis_bp
            obs[f"fwd_basis_{horizon}s_bp"] = future_basis
        observations.append(obs)
    result = {
        "observations": len(observations),
        "basis_bp": summarize([row["basis_bp"] for row in observations]),
        "spot_spread_bps": summarize([row["spot_spread_bps"] for row in observations]),
        "zero_token_volume_observations": sum(1 for row in observations if row.get("token_volume24h") == 0.0),
        "missing_token_volume_observations": sum(1 for row in observations if row.get("token_volume24h") is None),
    }
    for horizon in horizons_secs:
        key = f"fwd_basis_change_{horizon}s_bp"
        vals = [row[key] for row in observations if key in row]
        result[key] = summarize(vals)
        if vals:
            result[key]["median_abs_current_basis_when_present_bp"] = statistics.median(abs(row["basis_bp"]) for row in observations if key in row)
    return result


def analyze_basis(rwa_path: Path, spot_dir: Path, symbols: set[str], horizons_secs: list[int]) -> dict:
    rwa = load_rwa_rows(rwa_path, symbols)
    earliest_values = [rows[0]["ts_ms"] for rows in rwa.values() if rows]
    spot_start_ms = min(earliest_values) - 10_000 if earliest_values else None
    spot = load_spot_rows(spot_dir, symbols, spot_start_ms)
    return {
        "research_only": True,
        "method": "causal latest CEX spot quote at or before each public RWA snapshot; forward basis changes are descriptive evidence, not executable cross-venue PnL",
        "symbols": {
            symbol: analyze_symbol(rwa.get(symbol, []), spot.get(symbol, []), horizons_secs)
            for symbol in sorted(symbols)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rwa-path", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/bstock_rwa_public_snapshots.jsonl"))
    parser.add_argument("--spot-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream"))
    parser.add_argument("--symbols", default="MUU,AVGO,EWY,NVDA,CRCL,GOOGL,INTC,MRVL,MU,SQQQ,TQQQ,SOXL,SOXS")
    parser.add_argument("--horizons-secs", default="300,900,3600")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    symbols = {value.strip().upper() for value in args.symbols.split(",") if value.strip()}
    horizons = [int(value) for value in args.horizons_secs.split(",") if value.strip()]
    result = analyze_basis(args.rwa_path, args.spot_dir, symbols, horizons)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
