"""Freeze research-only bStock snapshot-race paper entries from causal tapes."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.binance_spot_execution_recorder import normalize_bstock_base

QUOTE_MAX_AGE_MS = 120_000
EXIT_OFFSETS_SECS = (1, 2, 5, 10, 20, 30, 60, 120)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_ms(value: str | int | float) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def hourly_paths(directory: Path, prefix: str, target_ms: int, hours_back: int = 1) -> list[Path]:
    cursor = datetime.fromtimestamp(target_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    paths = []
    for back in range(hours_back + 1):
        hour = cursor - timedelta(hours=back)
        for suffix in (".jsonl", ".jsonl.gz"):
            path = directory / f"{prefix}_{hour:%Y%m%d_%H}{suffix}"
            if path.exists():
                paths.append(path)
    return paths


def parse_rows(lines, keep=None) -> list[dict]:
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if keep is None or keep(row):
            rows.append(row)
    return rows


def read_rows(paths: list[Path], tail_bytes: int | None = 8_000_000, keep=None) -> list[dict]:
    rows = []
    for path in paths:
        try:
            if str(path).endswith(".gz") or tail_bytes is None:
                with open_text(path) as handle:
                    rows.extend(parse_rows(handle, keep))
            else:
                with path.open("rb") as handle:
                    handle.seek(0, 2)
                    size = handle.tell()
                    handle.seek(max(0, size - int(tail_bytes)))
                    rows.extend(parse_rows(handle.read().decode(errors="ignore").splitlines(), keep))
        except OSError:
            continue
    return rows


def row_recv_ms(row: dict) -> float | None:
    try:
        if row.get("recv_ms") is not None:
            return float(row["recv_ms"])
        if row.get("recv_unix") is not None:
            return float(row["recv_unix"]) * 1000.0
    except (TypeError, ValueError):
        return None
    return None


def latest_before(rows: list[dict], predicate, target_ms: int, max_age_ms: int = QUOTE_MAX_AGE_MS) -> dict | None:
    best = None
    best_ms = None
    for row in rows:
        if not predicate(row):
            continue
        recv_ms = row_recv_ms(row)
        if recv_ms is None:
            continue
        if recv_ms <= int(target_ms) and (best_ms is None or recv_ms > best_ms):
            best = row
            best_ms = recv_ms
    if best is None or best_ms is None or int(target_ms) - best_ms > int(max_age_ms):
        return None
    return best


def normalize_levels(levels) -> list[list[float]]:
    out = []
    for price, qty in levels or []:
        try:
            price = float(price)
            qty = float(qty)
        except (TypeError, ValueError):
            continue
        if price > 0.0 and qty > 0.0:
            out.append([price, qty])
    return out


def spot_depth_row(row: dict) -> dict | None:
    recv_ms = row_recv_ms(row)
    if recv_ms is None:
        return None
    if row.get("type") == "spot_ws_partial_depth":
        data = row.get("data") or {}
        bids, asks = data.get("bids"), data.get("asks")
    elif row.get("type") == "spot_depth20":
        bids, asks = row.get("bids"), row.get("asks")
    else:
        return None
    return {
        "recv_ms": recv_ms,
        "bids": normalize_levels(bids),
        "asks": normalize_levels(asks),
        "source_type": row.get("type"),
    }


def is_spot_depth_row(row: dict) -> bool:
    return row.get("type") in {"spot_ws_partial_depth", "spot_depth20"}


def futures_depth_row(row: dict) -> dict | None:
    if row.get("event") != "depthUpdate":
        return None
    data = row.get("data") or {}
    recv_ms = row_recv_ms(row)
    if recv_ms is None:
        return None
    return {
        "recv_ms": recv_ms,
        "bids": normalize_levels(data.get("b")),
        "asks": normalize_levels(data.get("a")),
        "source_type": row.get("event"),
    }


def sweep_notional(levels: list[list[float]], notional_usd: float, side: str) -> dict:
    remaining = float(notional_usd)
    quantity = 0.0
    cost = 0.0
    used = []
    for price, qty in levels:
        level_notional = price * qty
        take_notional = min(remaining, level_notional)
        take_qty = take_notional / price
        if take_notional > 0.0:
            used.append({"price": price, "quantity": take_qty, "notional_usd": take_notional})
        quantity += take_qty
        cost += take_notional
        remaining -= take_notional
        if remaining <= 1e-9:
            break
    complete = remaining <= 1e-9 and quantity > 0.0
    return {
        "side": side,
        "complete": complete,
        "requested_notional_usd": float(notional_usd),
        "filled_notional_usd": cost,
        "unfilled_notional_usd": max(0.0, remaining),
        "quantity": quantity,
        "vwap": cost / quantity if quantity > 0.0 else None,
        "levels": used,
    }


def sweep_quantity(levels: list[list[float]], quantity_target: float, side: str) -> dict:
    remaining = float(quantity_target)
    quantity = 0.0
    cost = 0.0
    used = []
    for price, qty in levels:
        take_qty = min(remaining, qty)
        take_notional = take_qty * price
        if take_qty > 0.0:
            used.append({"price": price, "quantity": take_qty, "notional_usd": take_notional})
        quantity += take_qty
        cost += take_notional
        remaining -= take_qty
        if remaining <= 1e-12:
            break
    complete = remaining <= 1e-12 and quantity > 0.0
    return {
        "side": side,
        "complete": complete,
        "requested_quantity": float(quantity_target),
        "filled_notional_usd": cost,
        "unfilled_quantity": max(0.0, remaining),
        "quantity": quantity,
        "vwap": cost / quantity if quantity > 0.0 else None,
        "levels": used,
    }


def midpoint(depth: dict) -> float | None:
    if not depth.get("bids") or not depth.get("asks"):
        return None
    return (depth["bids"][0][0] + depth["asks"][0][0]) / 2.0


def freeze_entry(
    spot_rows: list[dict],
    futures_rows: list[dict],
    symbol: str,
    snapshot_ms: int,
    decision_ms: int,
    forecast_net_increment_bp: float,
    notional_usd: float,
) -> dict:
    symbol, _ = normalize_bstock_base(symbol)
    spot = latest_before(
        spot_rows,
        lambda row: row.get("symbol") == symbol and is_spot_depth_row(row),
        decision_ms,
    )
    futures_symbol = f"{symbol}USDT"
    futures = latest_before(
        futures_rows,
        lambda row: row.get("symbol") == futures_symbol and row.get("event") == "depthUpdate",
        decision_ms,
    )
    _, token = normalize_bstock_base(symbol)
    base = {
        "freeze_type": "bstock_snapshot_race_entry_v1",
        "research_only": True,
        "live_trading_authorized": False,
        "symbol": symbol,
        "spot_symbol": f"{token}USDT",
        "perp_symbol": futures_symbol,
        "snapshot_utc": datetime.fromtimestamp(snapshot_ms / 1000.0, tz=timezone.utc).isoformat(),
        "decision_utc": datetime.fromtimestamp(decision_ms / 1000.0, tz=timezone.utc).isoformat(),
        "forecast_net_increment_bp": float(forecast_net_increment_bp),
        "notional_usd_target": float(notional_usd),
        "pre_registered_exit_offsets_secs": list(EXIT_OFFSETS_SECS),
        "no_ex_post_best_exit_selection": True,
    }
    if spot is None or futures is None:
        return {**base, "status": "fail_closed_missing_causal_executable_depth", "spot_depth_found": spot is not None, "futures_depth_found": futures is not None}
    spot_depth = spot_depth_row(spot)
    futures_depth = futures_depth_row(futures)
    spot_mid = midpoint(spot_depth)
    futures_mid = midpoint(futures_depth)
    if spot_mid is None or futures_mid is None:
        return {**base, "status": "fail_closed_empty_top_of_book"}
    spot_buy = sweep_notional(spot_depth["asks"], notional_usd, "buy_spot")
    if not spot_buy["complete"]:
        return {**base, "status": "fail_closed_insufficient_visible_spot_ask_depth", "spot_buy": spot_buy, "spot_depth": spot_depth}
    perp_short = sweep_quantity(futures_depth["bids"], spot_buy["quantity"], "short_perp")
    if not perp_short["complete"]:
        return {**base, "status": "fail_closed_insufficient_visible_perp_bid_depth", "spot_buy": spot_buy, "perp_short": perp_short}
    row = {
        **base,
        "status": "frozen_entry",
        "entry": {
            "spot_depth_recv_ms": spot_depth["recv_ms"],
            "perp_depth_recv_ms": futures_depth["recv_ms"],
            "spot_mid": spot_mid,
            "perp_mid": futures_mid,
            "spot_perp_mid_basis_bp": (spot_mid / futures_mid - 1.0) * 10_000.0,
            "spot_buy": spot_buy,
            "perp_short": perp_short,
            "spot_entry_cost_bp_vs_mid": (spot_buy["vwap"] / spot_mid - 1.0) * 10_000.0,
            "perp_entry_cost_bp_vs_mid": (1.0 - perp_short["vwap"] / futures_mid) * 10_000.0,
        },
        "evaluation_rule": "fixed offset arms only; separate multiplier credit from race/execution PnL; report fail-closed rather than inferring missing executable depth",
    }
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--snapshot-time-utc", required=True)
    parser.add_argument("--decision-time-utc")
    parser.add_argument("--forecast-net-increment-bp", type=float, required=True)
    parser.add_argument("--notional-usd", type=float, default=1000.0)
    parser.add_argument("--spot-race-dir", type=Path, required=True)
    parser.add_argument("--futures-depth-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    decision_ms = parse_ms(args.decision_time_utc) if args.decision_time_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    snapshot_ms = parse_ms(args.snapshot_time_utc)
    spot_paths = sorted({path for prefix in ("binance_spot_race_stream", "binance_spot_execution_stream") for path in hourly_paths(args.spot_race_dir, prefix, decision_ms)})
    futures_paths = hourly_paths(args.futures_depth_dir, "binance_execution_stream", decision_ms)
    canonical_base, _ = normalize_bstock_base(args.symbol)
    spot_keep = lambda row: row.get("symbol") == canonical_base and is_spot_depth_row(row)  # noqa: E731
    futures_keep = lambda row: row.get("symbol") == f"{canonical_base}USDT" and row.get("event") == "depthUpdate"  # noqa: E731
    spot_rows = read_rows(spot_paths, keep=spot_keep)
    futures_rows = read_rows(futures_paths, keep=futures_keep)
    row = freeze_entry(spot_rows, futures_rows, args.symbol, snapshot_ms, decision_ms, args.forecast_net_increment_bp, args.notional_usd)
    if row.get("status") == "fail_closed_missing_causal_executable_depth":
        full_spot_rows = read_rows(spot_paths, tail_bytes=None, keep=spot_keep)
        full_futures_rows = read_rows(futures_paths, tail_bytes=None, keep=futures_keep)
        if len(full_spot_rows) != len(spot_rows) or len(full_futures_rows) != len(futures_rows):
            row = freeze_entry(full_spot_rows, full_futures_rows, args.symbol, snapshot_ms, decision_ms, args.forecast_net_increment_bp, args.notional_usd)
            row["full_tape_fallback_used"] = True
    row["frozen_at_utc"] = utc_now()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0 if row.get("status") == "frozen_entry" else 2


if __name__ == "__main__":
    sys.exit(main())
