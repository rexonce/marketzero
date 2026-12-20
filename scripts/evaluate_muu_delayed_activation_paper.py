#!/usr/bin/env python3
"""Evaluate the frozen MUU delayed-activation paper experiment at fixed causal exits."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_ms(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except OSError:
        pass
    return rows


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def hourly_paths(directory: Path, prefix: str, start_ms: int, end_ms: int) -> list[Path]:
    cursor = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    last = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    out = []
    while cursor <= last:
        for suffix in (".jsonl", ".jsonl.gz"):
            path = directory / f"{prefix}_{cursor:%Y%m%d_%H}{suffix}"
            if path.exists():
                out.append(path)
        cursor += timedelta(hours=1)
    return out


def read_rows(paths: list[Path], keep) -> list[dict]:
    rows = []
    for path in paths:
        try:
            with open_text(path) as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if keep(row):
                        rows.append(row)
        except OSError:
            continue
    return rows


def recv_ms(row: dict) -> int | None:
    try:
        if row.get("recv_ms") is not None:
            return int(float(row["recv_ms"]))
        if row.get("recv_unix") is not None:
            return int(float(row["recv_unix"]) * 1000.0)
        if row.get("captured_ms") is not None:
            return int(float(row["captured_ms"]))
    except (TypeError, ValueError):
        return None
    return None


def latest_before(rows: list[dict], target_ms: int, max_age_ms: int) -> dict | None:
    best = None
    best_ms = None
    for row in rows:
        ms = recv_ms(row)
        if ms is None or ms > int(target_ms):
            continue
        if best_ms is None or ms > best_ms:
            best = row
            best_ms = ms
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


def spot_depth(row: dict) -> dict | None:
    if row.get("type") != "spot_depth20":
        return None
    ms = recv_ms(row)
    return {
        "recv_ms": ms,
        "bids": normalize_levels(row.get("bids")),
        "asks": normalize_levels(row.get("asks")),
    }


def perp_depth(row: dict) -> dict | None:
    if row.get("event") != "depthUpdate":
        return None
    data = row.get("data") or {}
    return {
        "recv_ms": recv_ms(row),
        "bids": normalize_levels(data.get("b")),
        "asks": normalize_levels(data.get("a")),
    }


def sweep_quantity(levels: list[list[float]], quantity_target: float, side: str) -> dict:
    remaining = float(quantity_target)
    quantity = 0.0
    notional = 0.0
    used = []
    for price, qty in levels:
        take = min(remaining, qty)
        if take > 0.0:
            used.append({"price": price, "quantity": take, "notional_usd": take * price})
        quantity += take
        notional += take * price
        remaining -= take
        if remaining <= 1e-12:
            break
    return {
        "side": side,
        "complete": remaining <= 1e-12 and quantity > 0.0,
        "requested_quantity": float(quantity_target),
        "quantity": quantity,
        "unfilled_quantity": max(0.0, remaining),
        "filled_notional_usd": notional,
        "vwap": notional / quantity if quantity > 0.0 else None,
        "levels": used,
    }


def rwa_multiplier(row: dict, symbol: str) -> float | None:
    try:
        value = (row.get("dynamic") or {}).get(symbol, {}).get("shares_multiplier")
        if value is not None:
            return float(value)
    except (TypeError, ValueError):
        pass
    for asset in row.get("assets") or []:
        if str(asset.get("ticker")) == symbol or str(asset.get("symbol")) == f"{symbol}B":
            try:
                return float(asset.get("multiplier"))
            except (TypeError, ValueError):
                return None
    try:
        value = (row.get("symbols") or {}).get(symbol, {}).get("ui_multiplier")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def rwa_trading_state(row: dict, symbol: str) -> dict:
    data = (row.get("dynamic") or {}).get(symbol) or {}
    market = row.get("market_status") or {}
    open_state = data.get("open_state", market.get("openState", market.get("open_state")))
    reason_code = data.get("reason_code", market.get("reasonCode", market.get("reason_code")))
    reason_msg = data.get("reason_msg", market.get("reasonMsg", market.get("reason_msg")))
    next_open_ms = data.get("next_open_ms", market.get("nextOpenTime", market.get("next_open_ms")))
    next_close_ms = data.get("next_close_ms", market.get("nextCloseTime", market.get("next_close_ms")))
    tradable = open_state is True and reason_code in (None, "TRADING")
    return {
        "open_state": open_state,
        "reason_code": reason_code,
        "reason_msg": reason_msg,
        "next_open_ms": next_open_ms,
        "next_close_ms": next_close_ms,
        "spot_tradable": tradable,
    }


def mark_tape_coverage(mark_rows: list[dict], entry_ms: int, exit_ms: int, max_gap_ms: int = 30_000) -> dict:
    times = sorted({ms for ms in (recv_ms(row) for row in mark_rows) if ms is not None and ms <= exit_ms})
    before_start = [value for value in times if value <= entry_ms]
    before_exit = [value for value in times if value <= exit_ms]
    start = max(before_start) if before_start else None
    end = max(before_exit) if before_exit else None
    relevant = [value for value in times if start is not None and end is not None and start <= value <= end]
    gaps = [b - a for a, b in zip(relevant, relevant[1:])]
    max_gap = max(gaps, default=0)
    end_age = exit_ms - end if end is not None else None
    complete = start is not None and end is not None and end_age <= int(max_gap_ms) and max_gap <= int(max_gap_ms)
    out = {
        "complete": complete,
        "first_coverage_ms": start,
        "last_coverage_ms": end,
        "max_gap_ms": max_gap,
        "end_age_ms": end_age,
        "coverage_rows": len(relevant),
    }
    if start is None:
        out["incomplete_reason"] = "no_mark_price_row_at_or_before_entry"
    elif end is None:
        out["incomplete_reason"] = "no_mark_price_row_at_or_before_exit"
    elif end_age > int(max_gap_ms):
        out["incomplete_reason"] = "mark_price_tape_stale_at_exit"
    elif max_gap > int(max_gap_ms):
        out["incomplete_reason"] = "mark_price_tape_gap_exceeds_coverage_threshold"
    return out


def funding_cash(entry_ms: int, exit_ms: int, perp_qty: float, mark_rows: list[dict]) -> dict:
    coverage = mark_tape_coverage(mark_rows, entry_ms, exit_ms)
    observed = {
        int((row.get("data") or {}).get("T"))
        for row in mark_rows
        if (row.get("data") or {}).get("T") and entry_ms < int((row.get("data") or {}).get("T")) <= exit_ms
    }
    settlements = sorted(observed)
    payments = []
    total = 0.0
    for settlement in settlements:
        candidates = []
        for row in mark_rows:
            data = row.get("data") or {}
            try:
                event_ms = int(data.get("E") or 0)
                received_ms = recv_ms(row)
                if received_ms is None or received_ms > exit_ms:
                    continue
                if int(data.get("T")) != settlement or event_ms >= settlement:
                    continue
                candidates.append((event_ms, row))
            except (TypeError, ValueError):
                continue
        if not candidates:
            payments.append({"settlement_utc": iso_ms(settlement), "status": "missing_causal_prefunding_rate"})
            continue
        _, row = max(candidates, key=lambda item: item[0])
        data = row["data"]
        rate = float(data.get("r") or 0.0)
        mark = float(data.get("p") or data.get("i") or 0.0)
        cash = float(perp_qty) * mark * rate
        total += cash
        payments.append({
            "settlement_utc": iso_ms(settlement),
            "rate": rate,
            "mark_price": mark,
            "cash_usd_short_position": cash,
            "rate_observation_event_ms": int(data.get("E") or 0),
            "rate_observation_recv_ms": recv_ms(row),
        })
    complete = coverage["complete"] and all(row.get("cash_usd_short_position") is not None for row in payments)
    return {
        "cash_usd": total,
        "payments": payments,
        "complete": complete,
        "settlement_count": len(settlements),
        "missing_settlement_count": sum(row.get("cash_usd_short_position") is None for row in payments),
        "tape_coverage": coverage,
        "settlement_schedule": "observed_next_funding_times_only; no invented fixed slots",
    }


def latest_freeze(rows: list[dict], freeze_type: str) -> dict:
    matches = [row for row in rows if row.get("freeze_type") == freeze_type]
    if not matches:
        raise ValueError(f"missing immutable freeze type {freeze_type}")
    return matches[-1]


def evaluate(paper: dict, withdrawal: dict, policy: dict, spot_rows: list[dict], depth_rows: list[dict], mark_rows: list[dict], rwa_rows: list[dict], now_ms: int) -> dict:
    activation_ms = parse_ms(policy["activation_utc"])
    entry_ms = parse_ms(paper["freeze_utc"])
    notional = float(paper["design"]["notional_usd_per_leg"])
    spot_qty = float(paper["hypothetical_fills"]["spot_buy"]["quantity"])
    perp_qty = float(paper["hypothetical_fills"]["perp_short"]["quantity"])
    raw_qty = float(withdrawal["hypothetical_raw_withdrawal_units"])
    entry_multiplier = float(withdrawal["current_ui_multiplier_m0"])
    entry_spot_cost = float(paper["hypothetical_fills"]["spot_buy"]["filled_usd"])
    entry_perp_proceeds = float(paper["hypothetical_fills"]["perp_short"]["filled_usd"])
    fixed_fees = notional * float(policy["exit_execution_rules"]["fixed_roundtrip_fee_bp"]) / 10_000.0
    arms = []
    for offset in policy["evaluation_offsets_after_activation_secs"]:
        target_ms = activation_ms + int(offset) * 1000
        arm = {"offset_secs": int(offset), "target_utc": iso_ms(target_ms)}
        if target_ms > now_ms:
            arms.append({**arm, "status": "not_yet_reached"})
            continue
        spot_row = latest_before(spot_rows, target_ms, 5_000)
        perp_row = latest_before(depth_rows, target_ms, 5_000)
        rwa_row = latest_before(rwa_rows, target_ms, 60_000)
        if spot_row is None or perp_row is None or rwa_row is None:
            arms.append({**arm, "status": "missing_causal_depth_or_multiplier", "spot_found": spot_row is not None, "perp_found": perp_row is not None, "multiplier_found": rwa_row is not None})
            continue
        spot_book = spot_depth(spot_row)
        perp_book = perp_depth(perp_row)
        multiplier = rwa_multiplier(rwa_row, str(paper.get("symbol") or "MUU"))
        trading_state = rwa_trading_state(rwa_row, str(paper.get("symbol") or "MUU"))
        if multiplier is None or not spot_book["bids"] or not perp_book["asks"]:
            arms.append({**arm, "status": "invalid_depth_or_multiplier"})
            continue
        venue_transition_before_exit = False
        if trading_state["open_state"] is True and trading_state.get("next_close_ms") is not None:
            venue_transition_before_exit = int(trading_state["next_close_ms"]) <= target_ms
        elif trading_state["open_state"] is False and trading_state.get("next_open_ms") is not None:
            venue_transition_before_exit = int(trading_state["next_open_ms"]) <= target_ms
        if venue_transition_before_exit:
            arms.append({**arm, "status": "stale_venue_state_at_session_boundary", "rwa_trading_state": trading_state})
            continue
        if not trading_state["spot_tradable"]:
            arms.append({**arm, "status": "venue_closed_non_executable", "rwa_trading_state": trading_state})
            continue
        control_qty = raw_qty * entry_multiplier
        treatment_qty = raw_qty * multiplier
        control_spot_exit = sweep_quantity(spot_book["bids"], control_qty, "sell_spot_control")
        treatment_spot_exit = sweep_quantity(spot_book["bids"], treatment_qty, "sell_spot_treatment")
        perp_exit = sweep_quantity(perp_book["asks"], perp_qty, "buyback_perp_short")
        if not control_spot_exit["complete"] or not treatment_spot_exit["complete"] or not perp_exit["complete"]:
            arms.append({**arm, "status": "fail_closed_incomplete_visible_exit_depth", "control_spot_exit": control_spot_exit, "treatment_spot_exit": treatment_spot_exit, "perp_exit": perp_exit})
            continue
        mechanical_edge_usd = treatment_spot_exit["filled_notional_usd"] - control_spot_exit["filled_notional_usd"]
        mechanical_edge_bp = mechanical_edge_usd / notional * 10_000.0
        funding = funding_cash(entry_ms, target_ms, perp_qty, mark_rows)
        if not funding["complete"]:
            arms.append({**arm,
                "status": "missing_causal_funding_evidence",
                "funding": funding,
                "mechanical_credit_edge_usd": mechanical_edge_usd,
                "mechanical_credit_edge_bp": mechanical_edge_bp,
                "mechanical_edge_note": "funding cancels in the treatment-control difference because both arms share the same perpetual hedge; total net returns remain blocked until funding coverage is complete",
            })
            continue
        control_gross = control_spot_exit["filled_notional_usd"] - entry_spot_cost + entry_perp_proceeds - perp_exit["filled_notional_usd"] + funding["cash_usd"]
        treatment_gross = treatment_spot_exit["filled_notional_usd"] - entry_spot_cost + entry_perp_proceeds - perp_exit["filled_notional_usd"] + funding["cash_usd"]
        control_net = control_gross - fixed_fees
        treatment_net = treatment_gross - fixed_fees
        arms.append({**arm,
            "status": "evaluated",
            "spot_depth_age_ms": target_ms - int(spot_row["recv_ms"]),
            "perp_depth_age_ms": target_ms - int(recv_ms(perp_row)),
            "multiplier_snapshot_age_ms": target_ms - int(recv_ms(rwa_row)),
            "entry_multiplier": entry_multiplier,
            "observed_multiplier": multiplier,
            "multiplier_increment_absolute": multiplier - entry_multiplier,
            "control_quantity_ui": control_qty,
            "treatment_quantity_ui": treatment_qty,
            "quantity_credit_ui_vs_control": treatment_qty - control_qty,
            "control_spot_exit_vwap": control_spot_exit["vwap"],
            "treatment_spot_exit_vwap": treatment_spot_exit["vwap"],
            "perp_exit_vwap": perp_exit["vwap"],
            "funding": funding,
            "fixed_roundtrip_fees_usd": fixed_fees,
            "control_net_pnl_usd": control_net,
            "treatment_net_pnl_usd": treatment_net,
            "mechanical_credit_edge_usd": treatment_net - control_net,
            "control_net_return_bp": control_net / notional * 10_000.0,
            "treatment_net_return_bp": treatment_net / notional * 10_000.0,
            "mechanical_credit_edge_bp": (treatment_net - control_net) / notional * 10_000.0,
        })
    row = {
        "event_type": "muu_delayed_activation_forward_evaluation",
        "research_only": True,
        "live_trading_authorized": False,
        "evaluation_utc": utc_now(),
        "symbol": paper.get("symbol"),
        "paper_freeze_sha256": paper.get("row_sha256"),
        "withdrawal_freeze_sha256": withdrawal.get("freeze_sha256"),
        "evaluation_policy_sha256": policy.get("row_sha256"),
        "activation_utc": policy.get("activation_utc"),
        "notional_usd_per_leg": notional,
        "frozen_spot_quantity_ui": spot_qty,
        "raw_quantity_from_withdrawal_plan": raw_qty,
        "treatment_is_mechanical_chain_measurement_not_customer_entitlement_proof": True,
        "no_ex_post_best_exit_selection": True,
        "arms": arms,
    }
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["evaluation_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-freeze", type=Path, required=True)
    parser.add_argument("--withdrawal-freeze", type=Path, required=True)
    parser.add_argument("--evaluation-policy", type=Path, required=True)
    parser.add_argument("--spot-dir", type=Path, required=True)
    parser.add_argument("--perp-depth-dir", type=Path, required=True)
    parser.add_argument("--perp-mark-dir", type=Path, required=True)
    parser.add_argument("--rwa-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spot-prefix", default="binance_spot_leveraged_stream")
    parser.add_argument("--asof-utc", default=None)
    args = parser.parse_args()
    paper = latest_freeze(read_jsonl(args.paper_freeze), "muu_delayed_activation_hypothetical_paper_trade_v1")
    withdrawal = latest_freeze(read_jsonl(args.withdrawal_freeze), "muu_delayed_activation_withdrawal_plan_v1")
    policy = latest_freeze(read_jsonl(args.evaluation_policy), "muu_delayed_activation_evaluation_policy_v1")
    now_ms = parse_ms(args.asof_utc) if args.asof_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    activation_ms = parse_ms(policy["activation_utc"])
    end_ms = min(now_ms, activation_ms + max(policy["evaluation_offsets_after_activation_secs"]) * 1000)
    start_ms = activation_ms - 3_600_000
    symbol = str(paper.get("symbol") or "MUU")
    spot_paths = hourly_paths(args.spot_dir, args.spot_prefix, start_ms, end_ms)
    depth_paths = hourly_paths(args.perp_depth_dir, "binance_execution_stream", start_ms, end_ms)
    mark_paths = hourly_paths(args.perp_mark_dir, "binance_execution_stream", parse_ms(paper["freeze_utc"]) - 3_600_000, end_ms)
    spot_rows = read_rows(spot_paths, lambda row: row.get("symbol") == symbol and row.get("type") == "spot_depth20")
    depth_rows = read_rows(depth_paths, lambda row: row.get("symbol") == f"{symbol}USDT" and row.get("event") == "depthUpdate")
    mark_rows = read_rows(mark_paths, lambda row: row.get("symbol") == f"{symbol}USDT" and row.get("event") == "markPriceUpdate")
    rwa_rows = [row for row in read_jsonl(args.rwa_path) if rwa_multiplier(row, symbol) is not None]
    row = evaluate(paper, withdrawal, policy, spot_rows, depth_rows, mark_rows, rwa_rows, now_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
