"""Research-only forward paper portfolio for hedged leveraged-ETF decay.

Policy: short each 2x leveraged single-stock perpetual and long twice the dollar
notional of its underlying perpetual, with causal aggressive visible-depth fills.
The underlying leg is rebalanced back to 2x the leveraged short notional at
pre-registered 21:05 UTC weekday times. Positive funding is income to shorts and
a cost to longs. No live orders are ever placed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PAIRS = {
    "MUU": {"underlying": "MU", "leverage": 2.0},
    "MVLL": {"underlying": "MRVL", "leverage": 2.0},
    "INTW": {"underlying": "INTC", "leverage": 2.0},
    "SNXX": {"underlying": "SNDK", "leverage": 2.0},
}
PERP_TAKER_FEE_RATE = 0.0004
QUOTE_MAX_AGE_MS = 10_000
REBALANCE_HOUR_UTC = 21
REBALANCE_MINUTE_UTC = 5
REBALANCE_RETRY_GRACE_MS = 15 * 60_000
TERMINAL_REBALANCE_STATUS = "failed_closed_missing_causal_depth_or_mark"
ESTIMATED_INITIAL_MARGIN_RATE = 0.05
ESTIMATED_MAINTENANCE_MARGIN_RATE = 0.025
MARGIN_CAPITAL_RATIOS = [0.25, 0.5, 1.0]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_ms(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).isoformat()


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def hourly_paths(directory: Path, prefix: str, target_ms: int, hours_back: int = 1) -> list[Path]:
    cursor = datetime.fromtimestamp(target_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    out = []
    for back in range(int(hours_back) + 1):
        hour = cursor - timedelta(hours=back)
        for suffix in (".jsonl", ".jsonl.gz"):
            path = directory / f"{prefix}_{hour:%Y%m%d_%H}{suffix}"
            if path.exists():
                out.append(path)
    return out


def read_rows(paths: list[Path], keep=None, tail_bytes: int | None = 12_000_000) -> list[dict]:
    rows = []
    for path in paths:
        try:
            if str(path).endswith(".gz") or tail_bytes is None:
                with open_text(path) as handle:
                    lines = handle
                    for line in lines:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if keep is None or keep(row):
                            rows.append(row)
            else:
                with path.open("rb") as handle:
                    handle.seek(0, 2)
                    size = handle.tell()
                    handle.seek(max(0, size - int(tail_bytes)))
                    for line in handle.read().decode(errors="ignore").splitlines():
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if keep is None or keep(row):
                            rows.append(row)
        except OSError:
            continue
    return rows


def row_ms(row: dict) -> int | None:
    try:
        if row.get("recv_ms") is not None:
            return int(float(row["recv_ms"]))
        if row.get("recv_unix") is not None:
            return int(float(row["recv_unix"]) * 1000.0)
    except (TypeError, ValueError):
        return None
    return None


def latest_before(rows: list[dict], symbol: str, event: str, target_ms: int, max_age_ms: int = QUOTE_MAX_AGE_MS) -> dict | None:
    best = None
    best_ms = None
    for row in rows:
        if row.get("symbol") != symbol or row.get("event") != event:
            continue
        ms = row_ms(row)
        if ms is None or ms > int(target_ms):
            continue
        if best_ms is None or ms > best_ms:
            best = row
            best_ms = ms
    if best is None or best_ms is None or int(target_ms) - best_ms > int(max_age_ms):
        return None
    return best


def load_symbol_rows(directory: Path, prefix: str, symbol: str, event: str, target_ms: int, hours_back: int = 1, max_age_ms: int = QUOTE_MAX_AGE_MS) -> list[dict]:
    paths = hourly_paths(directory, prefix, target_ms, hours_back=hours_back)
    return read_targeted_symbol_rows(paths, symbol, event, target_ms, max_age_ms=max_age_ms)


def levels(raw) -> list[list[float]]:
    out = []
    for price, qty in raw or []:
        try:
            p = float(price)
            q = float(qty)
        except (TypeError, ValueError):
            continue
        if p > 0.0 and q > 0.0:
            out.append([p, q])
    return out


def depth_parts(row: dict) -> dict:
    data = row.get("data") or {}
    return {"bids": levels(data.get("b")), "asks": levels(data.get("a"))}


def midpoint(depth: dict) -> float | None:
    if not depth.get("bids") or not depth.get("asks"):
        return None
    return (depth["bids"][0][0] + depth["asks"][0][0]) / 2.0


def sweep_notional(book: list[list[float]], notional_usd: float) -> dict:
    remaining = float(notional_usd)
    qty = 0.0
    cost = 0.0
    used = []
    for price, available in book:
        if remaining <= 1e-9:
            break
        level_notional = price * available
        take_notional = min(remaining, level_notional)
        take_qty = take_notional / price
        qty += take_qty
        cost += take_notional
        remaining -= take_notional
        used.append({"price": price, "quantity": take_qty, "notional_usd": take_notional})
    complete = remaining <= max(1e-7, float(notional_usd) * 1e-9)
    return {
        "complete": complete,
        "quantity": qty,
        "filled_notional_usd": cost,
        "unfilled_notional_usd": max(0.0, remaining),
        "vwap": cost / qty if qty > 0.0 else None,
        "levels": used,
    }


def apply_trade(state: dict, symbol: str, signed_quantity: float, price: float) -> dict:
    notional = abs(float(signed_quantity)) * float(price)
    fee = notional * PERP_TAKER_FEE_RATE
    state["cash_usd"] -= float(signed_quantity) * float(price)
    state["cash_usd"] -= fee
    state["positions"][symbol] = float(state["positions"].get(symbol) or 0.0) + float(signed_quantity)
    state["fees_usd"] = float(state.get("fees_usd") or 0.0) + fee
    return {"symbol": symbol, "signed_quantity": signed_quantity, "execution_price": price, "notional_usd": notional, "fee_usd": fee}


def matches_freeze(event: dict, freeze: dict) -> bool:
    return str(event.get("freeze_sha256") or "") == str(freeze.get("freeze_sha256") or "")


def terminal_rebalance_event(target_ms: int) -> dict:
    return {
        "event_type": "leveraged_decay_paper_rebalance",
        "status": TERMINAL_REBALANCE_STATUS,
        "scheduled_utc": iso_ms(target_ms),
        "trades": [],
    }


def positions_at_time(freeze: dict, events: list[dict], target_ms: int) -> dict:
    positions = {}
    freeze_ms = parse_ms(freeze["frozen_utc"])
    if freeze_ms < int(target_ms):
        for trade in freeze.get("opening_trades") or []:
            sym = str(trade["symbol"])
            positions[sym] = positions.get(sym, 0.0) + float(trade["signed_quantity"])
    timed_events = []
    for event in events:
        if not matches_freeze(event, freeze) or event.get("event_type") != "leveraged_decay_paper_rebalance" or event.get("status") != "executed_paper_rebalance":
            continue
        try:
            event_ms = parse_ms(event.get("scheduled_utc"))
        except (TypeError, ValueError):
            continue
        timed_events.append((event_ms, event))
    for event_ms, event in sorted(timed_events):
        if event_ms >= int(target_ms):
            continue
        for trade in event.get("trades") or []:
            sym = str(trade["symbol"])
            positions[sym] = positions.get(sym, 0.0) + float(trade["signed_quantity"])
    return positions


def initial_state() -> dict:
    return {"cash_usd": 0.0, "positions": {}, "fees_usd": 0.0, "funding_usd": 0.0}


def apply_trade_event(state: dict, trade: dict) -> None:
    state["cash_usd"] -= float(trade["signed_quantity"]) * float(trade["execution_price"])
    state["cash_usd"] -= float(trade["fee_usd"])
    sym = str(trade["symbol"])
    state["positions"][sym] = float(state["positions"].get(sym) or 0.0) + float(trade["signed_quantity"])
    state["fees_usd"] += float(trade["fee_usd"])


def reconstruct_state(freeze: dict, events: list[dict]) -> dict:
    state = initial_state()
    for trade in freeze.get("opening_trades") or []:
        apply_trade_event(state, trade)
    for event in events:
        if not matches_freeze(event, freeze):
            continue
        if event.get("event_type") == "leveraged_decay_paper_rebalance" and event.get("status") == "executed_paper_rebalance":
            for trade in event.get("trades") or []:
                apply_trade_event(state, trade)
        elif event.get("event_type") == "leveraged_decay_paper_funding" and event.get("status") == "applied":
            state["cash_usd"] += float(event.get("total_cashflow_usd") or 0.0)
            state["funding_usd"] += float(event.get("total_cashflow_usd") or 0.0)
    return state


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def reverse_lines(path: Path, chunk_size: int = 4 * 1024 * 1024):
    with path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        carry = b""
        while position > 0:
            read_size = min(int(chunk_size), position)
            position -= read_size
            handle.seek(position)
            data = handle.read(read_size) + carry
            parts = data.split(b"\n")
            carry = parts[0]
            for line in reversed(parts[1:]):
                if line:
                    yield line
        if carry:
            yield carry


def read_targeted_symbol_rows(paths: list[Path], symbol: str, event: str, target_ms: int, max_age_ms: int = QUOTE_MAX_AGE_MS) -> list[dict]:
    found = []
    oldest_needed = int(target_ms) - int(max_age_ms)
    for path in paths:
        if str(path).endswith(".gz"):
            rows = read_rows([path], keep=lambda row: row.get("symbol") == symbol and row.get("event") == event, tail_bytes=None)
            latest = latest_before(rows, symbol, event, target_ms, max_age_ms=max_age_ms)
            if latest is not None:
                found.append(latest)
            continue
        try:
            for line in reverse_lines(path):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ms = row_ms(row)
                if ms is None or ms > int(target_ms):
                    continue
                if ms < oldest_needed:
                    break
                if row.get("symbol") == symbol and row.get("event") == event:
                    found.append(row)
                    break
        except OSError:
            continue
        if found:
            break
    return found


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_multi_symbol_rows(directory: Path, prefix: str, symbols: set[str], event: str, target_ms: int, hours_back: int = 1) -> list[dict]:
    paths = hourly_paths(directory, prefix, target_ms, hours_back=hours_back)
    wanted = set(symbols)
    return read_rows(paths, keep=lambda row: row.get("symbol") in wanted and row.get("event") == event)


def depth_row_at(depth_dir: Path, symbol: str, target_ms: int, hours_back: int = 1) -> dict | None:
    rows = load_symbol_rows(depth_dir, "binance_execution_stream", symbol, "depthUpdate", target_ms, hours_back=hours_back)
    return latest_before(rows, symbol, "depthUpdate", target_ms)


def mark_row_at(mark_dir: Path, symbol: str, target_ms: int, hours_back: int = 1, max_age_ms: int = QUOTE_MAX_AGE_MS) -> dict | None:
    rows = load_symbol_rows(mark_dir, "binance_execution_stream", symbol, "markPriceUpdate", target_ms, hours_back=hours_back, max_age_ms=max_age_ms)
    return latest_before(rows, symbol, "markPriceUpdate", target_ms, max_age_ms=max_age_ms)


def execution_trade(depth: dict, side: str, notional_usd: float) -> dict | None:
    book = depth["asks"] if side == "buy" else depth["bids"]
    sweep = sweep_notional(book, notional_usd)
    if not sweep["complete"] or not sweep.get("vwap"):
        return None
    qty = float(sweep["quantity"])
    return {"signed_quantity": qty if side == "buy" else -qty, "execution_price": float(sweep["vwap"]), "sweep": sweep}


def freeze_portfolio(depth_dir: Path, out: Path, notional_usd: float, now_ms: int) -> dict:
    trades = []
    details = {}
    errors = []
    for lev, spec in PAIRS.items():
        und = spec["underlying"]
        lev_sym = f"{lev}USDT"
        und_sym = f"{und}USDT"
        lev_row = depth_row_at(depth_dir, lev_sym, now_ms)
        und_row = depth_row_at(depth_dir, und_sym, now_ms)
        if lev_row is None or und_row is None:
            errors.append({"pair": lev, "error": "missing_causal_depth"})
            continue
        lev_depth = depth_parts(lev_row)
        und_depth = depth_parts(und_row)
        lev_mid = midpoint(lev_depth)
        und_mid = midpoint(und_depth)
        lev_trade = execution_trade(lev_depth, "sell", notional_usd)
        if lev_trade is None or lev_mid is None or und_mid is None:
            errors.append({"pair": lev, "error": "insufficient_visible_leveraged_bid_depth"})
            continue
        lev_notional = abs(lev_trade["signed_quantity"]) * lev_trade["execution_price"]
        und_trade = execution_trade(und_depth, "buy", lev_notional * float(spec["leverage"]))
        if und_trade is None:
            errors.append({"pair": lev, "error": "insufficient_visible_underlying_ask_depth"})
            continue
        lev_trade["symbol"] = lev_sym
        und_trade["symbol"] = und_sym
        lev_trade["fee_usd"] = abs(lev_trade["signed_quantity"]) * lev_trade["execution_price"] * PERP_TAKER_FEE_RATE
        und_trade["fee_usd"] = abs(und_trade["signed_quantity"]) * und_trade["execution_price"] * PERP_TAKER_FEE_RATE
        trades.extend([lev_trade, und_trade])
        details[lev] = {
            "underlying": und,
            "leverage": float(spec["leverage"]),
            "leveraged_mid": lev_mid,
            "underlying_mid": und_mid,
            "leveraged_depth_recv_ms": row_ms(lev_row),
            "underlying_depth_recv_ms": row_ms(und_row),
            "leveraged_entry_cost_bp_vs_mid": (1.0 - lev_trade["execution_price"] / lev_mid) * 10_000.0,
            "underlying_entry_cost_bp_vs_mid": (und_trade["execution_price"] / und_mid - 1.0) * 10_000.0,
            "leveraged_short_notional_usd": lev_notional,
        }
    base = {
        "freeze_type": "leveraged_decay_perp_forward_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "frozen_utc": iso_ms(now_ms),
        "target_leveraged_short_notional_per_pair_usd": float(notional_usd),
        "pairs": PAIRS,
        "policy": {
            "leveraged_leg": "short one unit of 2x leveraged ETF perpetual",
            "hedge_leg": "long leverage-times dollar notional of underlying perpetual",
            "rebalance_rule": "at each weekday 21:05 UTC, trade only the underlying perpetual back to leverage times current leveraged short notional using aggressive visible depth",
            "funding_rule": "at each 00/08/16 UTC settlement, apply cashflow -quantity*mark_price*funding_rate; positive rate therefore benefits shorts and costs longs",
            "cost_rule": "visible aggressive depth plus 4bp taker fee per trade; no passive-fill credit",
        },
        "pre_registered_evaluation_hours": [24, 120, 240, 480],
    }
    if errors or not trades:
        return {**base, "status": "fail_closed_incomplete_pair_depth", "errors": errors, "pair_details": details}
    row = {**base, "status": "frozen_entry", "opening_trades": trades, "pair_details": details}
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def funding_boundaries(start_ms: int, end_ms: int) -> list[int]:
    start = datetime.fromtimestamp(int(start_ms) / 1000.0, tz=timezone.utc)
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    for days in range(60):
        for hour in (0, 8, 16):
            boundary = day + timedelta(days=days, hours=hour)
            ms = int(boundary.timestamp() * 1000.0)
            if int(start_ms) < ms <= int(end_ms):
                out.append(ms)
    return sorted(set(out))


def rebalance_times(start_ms: int, end_ms: int) -> list[int]:
    start = datetime.fromtimestamp(int(start_ms) / 1000.0, tz=timezone.utc)
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    for days in range(60):
        dt = day + timedelta(days=days, hours=REBALANCE_HOUR_UTC, minutes=REBALANCE_MINUTE_UTC)
        if dt.weekday() < 5:
            ms = int(dt.timestamp() * 1000.0)
            if int(start_ms) < ms <= int(end_ms):
                out.append(ms)
    return sorted(out)


def funding_event(state: dict, mark_dir: Path, boundary_ms: int, positions: dict | None = None) -> dict:
    rows = []
    total = 0.0
    missing = []
    positions = state.get("positions") if positions is None else positions
    for sym, qty in sorted((positions or {}).items()):
        if abs(qty) < 1e-12:
            continue
        mark = mark_row_at(mark_dir, sym, boundary_ms - 1, hours_back=2, max_age_ms=30_000)
        if mark is None:
            missing.append(sym)
            continue
        data = mark.get("data") or {}
        try:
            rate = float(data.get("r"))
            price = float(data.get("p"))
            next_ms = int(data.get("T"))
        except (TypeError, ValueError):
            missing.append(sym)
            continue
        if next_ms != int(boundary_ms):
            missing.append(sym)
            continue
        cashflow = -float(qty) * price * rate
        total += cashflow
        rows.append({"symbol": sym, "quantity": qty, "mark_price": price, "funding_rate": rate, "cashflow_usd": cashflow})
    if missing:
        return {"event_type": "leveraged_decay_paper_funding", "status": "unresolved_missing_causal_mark_rate", "boundary_utc": iso_ms(boundary_ms), "missing_symbols": missing}
    state["cash_usd"] += total
    state["funding_usd"] += total
    return {"event_type": "leveraged_decay_paper_funding", "status": "applied", "boundary_utc": iso_ms(boundary_ms), "rows": rows, "total_cashflow_usd": total, "cash_after_usd": state["cash_usd"]}


def rebalance_event(state: dict, depth_dir: Path, mark_dir: Path, target_ms: int) -> dict:
    trades = []
    details = {}
    missing = []
    for lev, spec in PAIRS.items():
        und = str(spec["underlying"])
        lev_sym = f"{lev}USDT"
        und_sym = f"{und}USDT"
        lev_mark = mark_row_at(mark_dir, lev_sym, target_ms, hours_back=2)
        und_mark = mark_row_at(mark_dir, und_sym, target_ms, hours_back=2)
        und_depth_row = depth_row_at(depth_dir, und_sym, target_ms, hours_back=2)
        if lev_mark is None or und_mark is None or und_depth_row is None:
            missing.append(lev)
            continue
        try:
            lev_price = float((lev_mark.get("data") or {}).get("p"))
            und_price = float((und_mark.get("data") or {}).get("p"))
        except (TypeError, ValueError):
            missing.append(lev)
            continue
        q_lev = float(state["positions"].get(lev_sym) or 0.0)
        q_und = float(state["positions"].get(und_sym) or 0.0)
        short_notional = -q_lev * lev_price
        target_notional = float(spec["leverage"]) * short_notional
        current_notional = q_und * und_price
        delta = target_notional - current_notional
        if abs(delta) < 1.0:
            details[lev] = {"status": "no_trade_below_one_dollar", "delta_notional_usd": delta}
            continue
        depth = depth_parts(und_depth_row)
        side = "buy" if delta > 0.0 else "sell"
        execution = execution_trade(depth, side, abs(delta))
        if execution is None:
            missing.append(lev)
            continue
        signed_qty = float(execution["signed_quantity"])
        price = float(execution["execution_price"])
        trade = apply_trade(state, und_sym, signed_qty, price)
        trade["pair"] = lev
        trade["target_notional_usd"] = target_notional
        trade["pre_trade_notional_usd"] = current_notional
        trades.append(trade)
        details[lev] = {"delta_notional_usd": delta, "execution_price": price, "signed_quantity": signed_qty}
    if missing and not trades:
        return {"event_type": "leveraged_decay_paper_rebalance", "status": "unresolved_missing_causal_depth_or_mark", "scheduled_utc": iso_ms(target_ms), "missing_pairs": missing}
    return {"event_type": "leveraged_decay_paper_rebalance", "status": "executed_paper_rebalance", "scheduled_utc": iso_ms(target_ms), "trades": trades, "pair_details": details, "missing_pairs": missing, "cash_after_usd": state["cash_usd"], "positions_after": dict(state["positions"])}


def pair_states(freeze: dict, events: list[dict]) -> dict:
    states = {lev: initial_state() for lev in PAIRS}
    symbol_to_pair = {}
    for lev, spec in PAIRS.items():
        symbol_to_pair[f"{lev}USDT"] = lev
        symbol_to_pair[f"{spec['underlying']}USDT"] = lev
    for trade in freeze.get("opening_trades") or []:
        pair = symbol_to_pair.get(str(trade.get("symbol")))
        if pair:
            apply_trade_event(states[pair], trade)
    for event in events:
        if not matches_freeze(event, freeze):
            continue
        if event.get("event_type") == "leveraged_decay_paper_rebalance" and event.get("status") == "executed_paper_rebalance":
            for trade in event.get("trades") or []:
                pair = str(trade.get("pair") or symbol_to_pair.get(str(trade.get("symbol"))) or "")
                if pair in states:
                    apply_trade_event(states[pair], trade)
        elif event.get("event_type") == "leveraged_decay_paper_funding" and event.get("status") == "applied":
            for row in event.get("rows") or []:
                pair = symbol_to_pair.get(str(row.get("symbol")))
                if pair in states:
                    cashflow = float(row.get("cashflow_usd") or 0.0)
                    states[pair]["cash_usd"] += cashflow
                    states[pair]["funding_usd"] += cashflow
    return states


def marks_for_positions(mark_dir: Path, positions: dict, now_ms: int) -> tuple[dict, list[str]]:
    rows = load_multi_symbol_rows(mark_dir, "binance_execution_stream", set(positions), "markPriceUpdate", now_ms, hours_back=1)
    marks = {}
    missing = []
    for sym in sorted(positions):
        row = latest_before(rows, sym, "markPriceUpdate", now_ms)
        if row is None:
            missing.append(sym)
            continue
        try:
            marks[sym] = float((row.get("data") or {}).get("p"))
        except (TypeError, ValueError):
            missing.append(sym)
    return marks, missing


def margin_scenarios(freeze: dict, positions: dict, marks: dict, ledger_equity_usd: float, missing_symbols: list[str] | None = None) -> dict:
    initial_leveraged_notional = float(freeze.get("target_leveraged_short_notional_per_pair_usd") or 0.0) * len(freeze.get("pairs") or [])
    gross_notional = sum(abs(float(qty) * float(marks.get(sym) or 0.0)) for sym, qty in (positions or {}).items() if sym in marks)
    scenarios = {}
    for ratio in MARGIN_CAPITAL_RATIOS:
        capital = float(ratio) * initial_leveraged_notional
        account_equity = capital + float(ledger_equity_usd)
        initial_margin = ESTIMATED_INITIAL_MARGIN_RATE * gross_notional
        maintenance_margin = ESTIMATED_MAINTENANCE_MARGIN_RATE * gross_notional
        scenarios[str(ratio)] = {
            "capital_usd": capital,
            "account_equity_usd": account_equity,
            "gross_notional_usd": gross_notional,
            "estimated_initial_margin_usd": initial_margin,
            "estimated_maintenance_margin_usd": maintenance_margin,
            "estimated_initial_margin_utilization": initial_margin / capital if capital > 0 else None,
            "estimated_maintenance_margin_ratio": maintenance_margin / account_equity if account_equity > 0 else None,
            "estimated_liquidation_breach": account_equity <= maintenance_margin,
        }
    incomplete = bool(missing_symbols)
    if incomplete:
        for scenario in scenarios.values():
            scenario["estimated_maintenance_margin_ratio"] = None
            scenario["estimated_liquidation_breach"] = None
    return {
        "status": "incomplete_marks_liquidation_unknown" if incomplete else "ok",
        "missing_symbols": list(missing_symbols or []),
        "capital_ratios": scenarios,
        "assumptions": {
            "margin_mode": "cross_margin_sum_of_absolute_position_notionals",
            "estimated_initial_margin_rate": ESTIMATED_INITIAL_MARGIN_RATE,
            "estimated_maintenance_margin_rate": ESTIMATED_MAINTENANCE_MARGIN_RATE,
            "limitations": "approximate margin stress overlay; excludes exact venue margin tiers, liquidation penalties, auto-deleveraging, oracle discontinuities, margin-transfer latency, and cross-asset collateral haircuts",
        },
    }


def snapshot_row(state: dict, freeze: dict, mark_dir: Path, now_ms: int, events: list[dict] | None = None) -> dict:
    marks, missing = marks_for_positions(mark_dir, state["positions"], now_ms)
    market_value = sum(float(qty) * float(marks.get(sym) or 0.0) for sym, qty in state["positions"].items() if sym in marks)
    equity = float(state["cash_usd"]) + market_value
    initial_notional = sum(float(x.get("leveraged_short_notional_usd") or 0.0) for x in (freeze.get("pair_details") or {}).values())
    pair_rows = {}
    if events is not None:
        for pair, pair_state in pair_states(freeze, events).items():
            pair_market_value = sum(float(qty) * float(marks.get(sym) or 0.0) for sym, qty in pair_state["positions"].items() if sym in marks)
            pair_equity = float(pair_state["cash_usd"]) + pair_market_value
            pair_initial = float((freeze.get("pair_details") or {}).get(pair, {}).get("leveraged_short_notional_usd") or 0.0)
            pair_rows[pair] = {
                "cash_usd": pair_state["cash_usd"],
                "positions": dict(pair_state["positions"]),
                "market_value_usd": pair_market_value,
                "equity_usd": pair_equity,
                "fees_usd": pair_state["fees_usd"],
                "funding_usd": pair_state["funding_usd"],
                "equity_return_bp": pair_equity / pair_initial * 10_000.0 if pair_initial > 0.0 else None,
            }
    margin = margin_scenarios(freeze, state["positions"], marks, equity, missing_symbols=missing)
    return {
        "event_type": "leveraged_decay_paper_snapshot",
        "research_only": True,
        "captured_utc": iso_ms(now_ms),
        "freeze_sha256": freeze.get("freeze_sha256"),
        "status": "ok" if not missing else "missing_causal_marks",
        "missing_symbols": missing,
        "cash_usd": state["cash_usd"],
        "positions": dict(state["positions"]),
        "marks": marks,
        "market_value_usd": market_value,
        "equity_usd": equity,
        "fees_usd": state["fees_usd"],
        "funding_usd": state["funding_usd"],
        "initial_leveraged_short_notional_usd": initial_notional,
        "equity_return_on_initial_leveraged_short_notional_bp": equity / initial_notional * 10_000.0 if initial_notional > 0.0 else None,
        "pairs": pair_rows,
        "margin": margin,
    }


def due_unprocessed_times(times: list[int], processed: set[int]) -> list[int]:
    return [x for x in times if int(x) not in processed]


def run_monitor(freeze_path: Path, events_path: Path, depth_dir: Path, mark_dir: Path, interval_secs: float) -> None:
    while True:
        freezes = [r for r in read_jsonl(freeze_path) if r.get("freeze_type") == "leveraged_decay_perp_forward_v0_1"]
        if not freezes:
            time.sleep(interval_secs)
            continue
        freeze = freezes[-1]
        if freeze.get("status") != "frozen_entry":
            time.sleep(interval_secs)
            continue
        events = read_jsonl(events_path)
        state = reconstruct_state(freeze, events)
        freeze_ms = parse_ms(freeze["frozen_utc"])
        now_ms = int(time.time() * 1000)
        processed_funding = {parse_ms(e["boundary_utc"]) for e in events if matches_freeze(e, freeze) and e.get("event_type") == "leveraged_decay_paper_funding" and e.get("status") == "applied"}
        processed_rebalance = {parse_ms(e["scheduled_utc"]) for e in events if matches_freeze(e, freeze) and e.get("event_type") == "leveraged_decay_paper_rebalance" and e.get("status") in {"executed_paper_rebalance", TERMINAL_REBALANCE_STATUS}}
        actions = []
        for boundary in due_unprocessed_times(funding_boundaries(freeze_ms, now_ms), processed_funding):
            actions.append((boundary, "funding"))
        for rebalance in due_unprocessed_times(rebalance_times(freeze_ms, now_ms), processed_rebalance):
            actions.append((rebalance, "rebalance"))
        for target_ms, kind in sorted(actions):
            # Reconstruct causal state only up to this action. Since funding and rebalance
            # times never coincide, applying in timestamp order is sufficient.
            if kind == "funding":
                event = funding_event(state, mark_dir, target_ms, positions=positions_at_time(freeze, events, target_ms))
            else:
                event = rebalance_event(state, depth_dir, mark_dir, target_ms)
                if event.get("status") != "executed_paper_rebalance" and now_ms > target_ms + REBALANCE_RETRY_GRACE_MS:
                    event = terminal_rebalance_event(target_ms)
            event["research_only"] = True
            event["freeze_sha256"] = freeze.get("freeze_sha256")
            duplicate_unresolved = (
                event.get("status") == "unresolved_missing_causal_depth_or_mark"
                and any(
                    matches_freeze(existing, freeze)
                    and existing.get("event_type") == event.get("event_type")
                    and existing.get("status") == event.get("status")
                    and existing.get("scheduled_utc" if kind == "rebalance" else "boundary_utc") == event.get("scheduled_utc" if kind == "rebalance" else "boundary_utc")
                    for existing in events
                )
            )
            if not duplicate_unresolved:
                append_jsonl(events_path, event)
                events.append(event)
            if kind == "rebalance" and event.get("status") not in {"executed_paper_rebalance", TERMINAL_REBALANCE_STATUS}:
                # Later hedge adjustments must not bypass an unexecuted earlier adjustment;
                # otherwise a later retry could not be inserted without invalidating their sizes.
                break
        append_jsonl(events_path, snapshot_row(state, freeze, mark_dir, now_ms, events=read_jsonl(events_path)))
        time.sleep(max(5.0, float(interval_secs)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "monitor"])
    parser.add_argument("--depth-dir", type=Path, required=True)
    parser.add_argument("--mark-dir", type=Path, required=True)
    parser.add_argument("--freeze-out", type=Path, required=True)
    parser.add_argument("--events-out", type=Path, required=True)
    parser.add_argument("--notional-usd", type=float, default=250.0)
    parser.add_argument("--interval-secs", type=float, default=60.0)
    args = parser.parse_args()
    if args.mode == "freeze":
        row = freeze_portfolio(args.depth_dir, args.freeze_out, args.notional_usd, int(time.time() * 1000))
        append_jsonl(args.freeze_out, row)
        print(json.dumps({"status": row.get("status"), "freeze_sha256": row.get("freeze_sha256"), "trades": len(row.get("opening_trades") or [])}))
        return 0
    run_monitor(args.freeze_out, args.events_out, args.depth_dir, args.mark_dir, args.interval_secs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
