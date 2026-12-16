"""Analyze post-record-snapshot stale-price races in forward bStock depth tapes."""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_ms(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def load_spot_rows(paths: list[Path], symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    rows = []
    for path in paths:
        try:
            handle = open_text(path)
        except OSError:
            continue
        with handle:
            for line in handle:
                if "spot_depth" not in line and "spot_agg_trades" not in line and "spot_ws_" not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(row.get("symbol") or "").upper() != symbol.upper():
                    continue
                try:
                    recv_ms = int(row["recv_ms"])
                except (KeyError, TypeError, ValueError):
                    continue
                if start_ms <= recv_ms <= end_ms:
                    rows.append(row)
    return sorted(rows, key=lambda row: int(row["recv_ms"]))


def nearest_row(rows: list[dict], target_ms: int, max_distance_ms: int) -> dict | None:
    best = None
    best_distance = None
    for row in rows:
        distance = abs(int(row["recv_ms"]) - int(target_ms))
        if best_distance is None or distance < best_distance:
            best = row
            best_distance = distance
    if best is None or best_distance is None or best_distance > int(max_distance_ms):
        return None
    return {**best, "distance_ms": best_distance}


def depth_book(row: dict) -> tuple[list, list]:
    if row.get("type") == "spot_ws_book_ticker":
        data = row.get("data") or {}
        try:
            return [[float(data["b"]), float(data["B"])]], [[float(data["a"]), float(data["A"])]]
        except (KeyError, TypeError, ValueError):
            return [], []
    data = row.get("data") if row.get("type") == "spot_ws_partial_depth" else row
    if not isinstance(data, dict):
        return [], []
    return data.get("bids") or [], data.get("asks") or []


def nearest_depth_row(rows: list[dict], target_ms: int, max_distance_ms: int) -> dict | None:
    candidates = []
    for row in rows:
        distance = abs(int(row["recv_ms"]) - int(target_ms))
        if distance <= int(max_distance_ms):
            candidates.append((distance, row))
    if not candidates:
        return None
    full_depth = [(distance, row) for distance, row in candidates if row.get("type") != "spot_ws_book_ticker"]
    distance, row = min(full_depth or candidates, key=lambda item: item[0])
    return {**row, "distance_ms": distance}


def mid(row: dict) -> float | None:
    try:
        bids, asks = depth_book(row)
        return (float(bids[0][0]) + float(asks[0][0])) / 2.0
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def sell_vwap(bids: list[list[float]], notional_usd: float) -> dict:
    remaining = float(notional_usd)
    cost = 0.0
    quantity = 0.0
    levels = 0
    for price, qty in bids or []:
        price = float(price)
        qty = float(qty)
        if price <= 0.0 or qty <= 0.0:
            continue
        level_notional = price * qty
        take_notional = min(remaining, level_notional)
        take_qty = take_notional / price
        cost += take_notional
        quantity += take_qty
        remaining -= take_notional
        levels += 1
        if remaining <= 1e-9:
            break
    complete = remaining <= 1e-9 and quantity > 0.0
    return {
        "complete": complete,
        "vwap": cost / quantity if quantity > 0.0 else None,
        "filled_notional_usd": cost,
        "unfilled_notional_usd": max(0.0, remaining),
        "levels_used": levels,
    }


def visible_bid_notional(bids: list[list[float]]) -> float:
    return sum(float(price) * float(qty) for price, qty in bids or [] if float(price) > 0.0 and float(qty) > 0.0)


def iter_normalized_trades(rows: list[dict]):
    for row in rows:
        if row.get("type") == "spot_ws_agg_trade":
            data = row.get("data") or {}
            try:
                yield {
                    "agg_id": int(data["a"]),
                    "trade_time_ms": int(data["T"]),
                    "price": float(data["p"]),
                    "quantity": float(data["q"]),
                    "buyer_maker": bool(data.get("m")),
                }
            except (KeyError, TypeError, ValueError):
                continue
            continue
        for trade in row.get("trades") or []:
            yield trade


def trade_window_stats(rows: list[dict], start_ms: int, end_ms: int) -> dict:
    quantity = 0.0
    notional = 0.0
    count = 0
    seen = set()
    for trade in iter_normalized_trades(rows):
        try:
            ts = int(trade["trade_time_ms"])
            price = float(trade["price"])
            qty = float(trade["quantity"])
            key = int(trade["agg_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if key in seen:
            continue
        if start_ms <= ts < end_ms:
            seen.add(key)
            quantity += qty
            notional += qty * price
            count += 1
    return {
        "trade_count": count,
        "quantity": quantity,
        "notional_usd": notional,
        "vwap": notional / quantity if quantity > 0.0 else None,
    }


def analyze_snapshot_race(
    rows: list[dict],
    symbol: str,
    snapshot_ms: int,
    notional_usd: float = 1000.0,
    pre_window_secs: float = 30.0,
    equilibrium_start_secs: float = 180.0,
    equilibrium_end_secs: float = 300.0,
) -> dict:
    depth = [row for row in rows if row.get("type") in {"spot_depth20", "spot_ws_partial_depth", "spot_ws_book_ticker"}]
    trades = [row for row in rows if row.get("type") in {"spot_agg_trades", "spot_ws_agg_trade"}]
    pre_start = snapshot_ms - int(pre_window_secs * 1000)
    pre_end = snapshot_ms - 3000
    pre_mids = [mid(row) for row in depth if pre_start <= int(row["recv_ms"]) <= pre_end]
    pre_mids = [value for value in pre_mids if value is not None]
    eq_start = snapshot_ms + int(equilibrium_start_secs * 1000)
    eq_end = snapshot_ms + int(equilibrium_end_secs * 1000)
    eq_mids = [mid(row) for row in depth if eq_start <= int(row["recv_ms"]) <= eq_end]
    eq_mids = [value for value in eq_mids if value is not None]
    base = {
        "event_type": "bstock_snapshot_race_analysis",
        "research_only": True,
        "live_trading_authorized": False,
        "symbol": symbol.upper(),
        "snapshot_utc": iso_ms(snapshot_ms),
        "notional_usd": float(notional_usd),
        "depth_rows": len(depth),
        "pre_depth_rows": len([row for row in depth if pre_start <= int(row["recv_ms"]) <= pre_end]),
        "equilibrium_depth_rows": len(eq_mids),
    }
    if not pre_mids or not eq_mids:
        return {**base, "status": "insufficient_pre_or_equilibrium_depth"}
    pre_mid = statistics.median(pre_mids)
    eq_mid = statistics.median(eq_mids)
    offsets = []
    post_depth = [row for row in depth if int(row["recv_ms"]) >= snapshot_ms]
    for offset_secs in (1, 2, 5, 10, 20, 30, 60):
        row = nearest_depth_row(post_depth, snapshot_ms + offset_secs * 1000, 1800)
        if row is None:
            offsets.append({"offset_secs": offset_secs, "status": "missing_depth"})
            continue
        bids, asks = depth_book(row)
        bid = float(bids[0][0]) if bids else None
        ask = float(asks[0][0]) if asks else None
        sale = sell_vwap(bids, notional_usd)
        offsets.append({
            "offset_secs": offset_secs,
            "depth_type": row.get("type"),
            "captured_utc": row.get("ts"),
            "distance_ms": row.get("distance_ms"),
            "best_bid": bid,
            "best_ask": ask,
            "best_bid_premium_vs_equilibrium_bp": None if bid is None else (bid / eq_mid - 1.0) * 10_000.0,
            "visible_bid_notional_usd": visible_bid_notional(bids),
            "fixed_notional_sale": sale,
            "fixed_notional_sale_premium_vs_equilibrium_bp": None if not sale.get("vwap") else (float(sale["vwap"]) / eq_mid - 1.0) * 10_000.0,
        })
    trade_windows = {
        "0_to_20s": trade_window_stats(trades, snapshot_ms, snapshot_ms + 20_000),
        "0_to_120s": trade_window_stats(trades, snapshot_ms, snapshot_ms + 120_000),
    }
    first = next((row for row in offsets if row.get("best_bid") is not None), {})
    return {
        **base,
        "status": "analyzed",
        "pre_snapshot_reference_mid": pre_mid,
        "post_equilibrium_mid": eq_mid,
        "snapshot_adjustment_bp": (eq_mid / pre_mid - 1.0) * 10_000.0,
        "first_visible_bid_premium_bp": first.get("best_bid_premium_vs_equilibrium_bp"),
        "first_visible_bid_offset_secs": first.get("offset_secs"),
        "offset_metrics": offsets,
        "trade_windows": trade_windows,
        "diagnostic_note": "visible REST depth is evidence of displayed liquidity, not proof of executable queue position or actual fills",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--snapshot-time-utc", required=True)
    parser.add_argument("--notional-usd", type=float, default=1000.0)
    parser.add_argument("--window-mins", type=float, default=12.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    snapshot_ms = parse_ms(args.snapshot_time_utc)
    half_window = int(float(args.window_mins) * 30_000.0)
    rows = load_spot_rows(args.paths, args.symbol, snapshot_ms - half_window, snapshot_ms + half_window)
    result = analyze_snapshot_race(rows, args.symbol, snapshot_ms, notional_usd=args.notional_usd)
    result["analysis_utc"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(result, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
