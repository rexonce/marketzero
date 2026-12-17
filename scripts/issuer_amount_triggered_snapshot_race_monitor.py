"""Freeze paper snapshot-carry entries when issuer exact distribution amounts appear."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate_bstock_snapshot_race_forward import special_funding_settlement_ms
from scripts.exact_triggered_snapshot_race_monitor import (
    FIXED_ROUNDTRIP_FEE_BP,
    SAFETY_MARGIN_BP,
    append_row,
    canonical_symbol,
    edge_metrics,
    load_causal_rows,
    load_latest_mark_row,
    regular_funding_evidence,
    rehash_trigger_row,
)
from scripts.freeze_bstock_snapshot_race_entry import freeze_entry, parse_ms

LEVERAGED_SYMBOLS = {
    "INTW", "KORU", "MUU", "MVLL", "SKDD", "SKUU", "SNXX",
    "SOXL", "SOXS", "SQQQ", "TMF", "TQQQ", "UVXY",
}
OFFICIAL_SOURCE_MARKERS = ("proshares_official", "direxion_official", "graniteshares_official", "tradr_official")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def exact_amount_rows(rows: list[dict], min_ex_date: str | None = None, asof_ms: int | None = None) -> dict[tuple[str, str], dict]:
    latest = {}
    for row in rows:
        symbol_raw = row.get("symbol")
        ex_date = str(row.get("ex_date") or "")
        amount = row.get("dividend_rate_usd")
        source = str(row.get("source") or "")
        if not symbol_raw or not ex_date or amount is None:
            continue
        if not any(marker in source for marker in OFFICIAL_SOURCE_MARKERS):
            continue
        if str(row.get("amount_status") or "").lower() == "estimated":
            continue
        if min_ex_date and ex_date < min_ex_date:
            continue
        try:
            symbol = canonical_symbol(str(symbol_raw))
            amount = float(amount)
            captured_ms = parse_ms(row.get("captured_utc"))
        except (ValueError, TypeError):
            continue
        if asof_ms is not None and captured_ms > int(asof_ms):
            continue
        if symbol not in LEVERAGED_SYMBOLS or amount < 0.0:
            continue
        key = (symbol, ex_date)
        item = dict(row, symbol=symbol, dividend_rate_usd=amount, captured_ms=captured_ms)
        if key not in latest or captured_ms >= int(latest[key]["captured_ms"]):
            latest[key] = item
    return {key: row for key, row in latest.items() if float(row["dividend_rate_usd"]) > 0.0}


def seen_event_keys(path: Path) -> set[tuple[str, str]]:
    rows = read_jsonl(path)
    out = set()
    for row in rows:
        event = row.get("trigger_event") or {}
        symbol = event.get("symbol") or row.get("symbol")
        ex_date = event.get("ex_date")
        if symbol and ex_date:
            out.add((str(symbol), str(ex_date)))
    return out


def net70_amount_yield_bp(amount_usd: float, execution_price: float) -> float | None:
    try:
        amount = float(amount_usd)
        price = float(execution_price)
    except (TypeError, ValueError):
        return None
    if amount <= 0.0 or price <= 0.0:
        return None
    return 0.7 * amount / price * 10_000.0


def component_float(value) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def tax_adjusted_amount_usd(event: dict) -> tuple[float, dict]:
    total = float(event.get("dividend_rate_usd") or 0.0)
    components = event.get("distribution_components_usd") if isinstance(event.get("distribution_components_usd"), dict) else event
    ordinary_income = component_float(components.get("cash_dividend"))
    exempt_components = {
        "short_term_capital_gain": component_float(components.get("short_term_capital_gain")),
        "long_term_capital_gain": component_float(components.get("long_term_capital_gain")),
        "return_of_capital": component_float(components.get("return_of_capital")),
    }
    exempt_amount = sum(max(0.0, value) for value in exempt_components.values())
    ordinary_amount = max(0.0, ordinary_income)
    component_sum = exempt_amount + ordinary_amount
    if component_sum <= 0.0 or component_sum + 1e-9 < total:
        ordinary_amount += max(0.0, total - component_sum)
    adjusted = min(total, exempt_amount + 0.7 * ordinary_amount)
    detail = {
        **exempt_components,
        "ordinary_income_amount_usd": ordinary_amount,
        "exempt_amount_usd": exempt_amount,
        "tax_adjusted_amount_usd": adjusted,
        "tax_model": "capital_gain_and_return_of_capital_gross_ordinary_income_net70_conservative",
    }
    return adjusted, detail


def amount_yield_bp(amount_usd: float, execution_price: float) -> float | None:
    try:
        amount = float(amount_usd)
        price = float(execution_price)
    except (TypeError, ValueError):
        return None
    if amount <= 0.0 or price <= 0.0:
        return None
    return amount / price * 10_000.0


def exdate_snapshot_ms(ex_date: str) -> int:
    day = date.fromisoformat(ex_date)
    noon_utc = datetime.combine(day, dt_time(12, 0), tzinfo=timezone.utc)
    return special_funding_settlement_ms(int(noon_utc.timestamp() * 1000.0))


def amount_trigger_row(event: dict, spot_dir: Path, futures_dir: Path, notional_usd: float, min_edge_bp: float, now_ms: int, mark_dir: Path | None = None) -> dict:
    symbol = str(event["symbol"])
    ex_date = str(event["ex_date"])
    snapshot_ms = exdate_snapshot_ms(ex_date)
    amount = float(event["dividend_rate_usd"])
    base = {
        "trigger_policy_name": "issuer_exact_amount_snapshot_carry_v0_1",
        "trigger_event": event,
        "trigger_detected_utc": datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).isoformat(),
        "snapshot_cutoff_utc": datetime.fromtimestamp(snapshot_ms / 1000, tz=timezone.utc).isoformat(),
        "lead_seconds_remaining_at_detection": (snapshot_ms - now_ms) / 1000.0,
        "fixed_roundtrip_fee_bp": FIXED_ROUNDTRIP_FEE_BP,
        "safety_margin_bp": SAFETY_MARGIN_BP,
    }
    if now_ms >= snapshot_ms:
        return rehash_trigger_row({
            "freeze_type": "bstock_snapshot_race_entry_v1",
            "research_only": True,
            "live_trading_authorized": False,
            "symbol": symbol,
            "status": "issuer_amount_no_entry_snapshot_already_passed",
            "decision": "cash",
            "snapshot_utc": datetime.fromtimestamp(snapshot_ms / 1000, tz=timezone.utc).isoformat(),
            "decision_utc": datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).isoformat(),
            **base,
        })
    spot_rows, futures_rows = load_causal_rows(spot_dir, futures_dir, symbol, now_ms)
    # Convert the exact cash amount into a conservative net70 yield using the
    # causal visible execution price, not midpoint. The paper position buys at
    # ask, so crediting the midpoint yield would overstate dollars of credit.
    probe = freeze_entry(spot_rows, futures_rows, symbol, snapshot_ms, now_ms, 0.0, notional_usd, quote_cutoff_ms=now_ms - 1)
    entry_probe = probe.get("entry") or {}
    spot_buy = entry_probe.get("spot_buy") or {}
    conversion_price = spot_buy.get("vwap") if spot_buy.get("complete") else None
    conversion_basis = "causal_visible_spot_execution_vwap"
    if conversion_price is None:
        conversion_price = entry_probe.get("spot_mid")
        conversion_basis = "causal_spot_mid_fallback_no_complete_entry"
    tax_adjusted_amount, tax_detail = tax_adjusted_amount_usd(event)
    exact_bp = amount_yield_bp(tax_adjusted_amount, conversion_price) if conversion_price is not None else None
    if exact_bp is None or exact_bp <= 0.0:
        row = dict(probe)
        row["status"] = "issuer_amount_no_entry_invalid_exact_yield"
        row["decision"] = "cash"
    else:
        row = freeze_entry(spot_rows, futures_rows, symbol, snapshot_ms, now_ms, exact_bp, notional_usd, quote_cutoff_ms=now_ms - 1)
    row.update(base)
    row["issuer_exact_amount_usd"] = amount
    row["net70_amount_increment_bp"] = net70_amount_yield_bp(amount, conversion_price) if conversion_price is not None else None
    row["tax_adjusted_amount_increment_bp"] = exact_bp
    row.update({f"tax_component_{k}": v for k, v in tax_detail.items()})
    row["amount_conversion_price"] = conversion_price
    row["amount_conversion_basis"] = conversion_basis
    final_exit_ms = snapshot_ms + 120_000
    mark_row = load_latest_mark_row(mark_dir, symbol, now_ms)
    funding_edge_bp, funding_detail, funding_error = regular_funding_evidence(mark_row, now_ms, final_exit_ms)
    row.update(funding_detail)
    if row.get("status") == "frozen_entry" and funding_error:
        row["status"] = f"issuer_amount_no_entry_{funding_error}"
        row["decision"] = "cash"
    elif row.get("status") == "frozen_entry" and exact_bp is not None:
        metrics = edge_metrics(row, exact_bp, funding_edge_bp)
        row.update(metrics)
        if float(metrics["expected_net_edge_bp"]) < float(min_edge_bp):
            row["status"] = "issuer_amount_no_entry_nonpositive_edge"
            row["decision"] = "cash"
        else:
            row["decision"] = "paper_enter"
    else:
        row["decision"] = "cash"
    return rehash_trigger_row(row)


def within_decision_window(ex_date: str, now_ms: int, max_lead_secs: float) -> bool:
    return int(now_ms) >= exdate_snapshot_ms(ex_date) - int(float(max_lead_secs) * 1000.0)


def event_still_current(path: Path, key: tuple[str, str], event: dict, min_ex_date: str | None, asof_ms: int) -> bool:
    latest = exact_amount_rows(read_jsonl(path), min_ex_date, asof_ms).get(key)
    if latest is None:
        return False
    return (
        float(latest.get("dividend_rate_usd") or 0.0) == float(event.get("dividend_rate_usd") or 0.0)
        and int(latest.get("captured_ms") or 0) == int(event.get("captured_ms") or 0)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar-path", type=Path, required=True)
    parser.add_argument("--spot-race-dir", type=Path, required=True)
    parser.add_argument("--futures-depth-dir", type=Path, required=True)
    parser.add_argument("--futures-mark-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--notional-usd", type=float, default=1000.0)
    parser.add_argument("--min-edge-bp", type=float, default=0.0)
    parser.add_argument("--interval-secs", type=float, default=5.0)
    parser.add_argument("--max-lead-secs", type=float, default=6 * 3600.0)
    parser.add_argument("--min-ex-date")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    seen = seen_event_keys(args.out)
    while True:
        now_ms = int(time.time() * 1000.0)
        events = exact_amount_rows(read_jsonl(args.calendar_path), args.min_ex_date, now_ms)
        for key, event in sorted(events.items()):
            if key in seen or int(event["captured_ms"]) > now_ms:
                continue
            if not within_decision_window(key[1], now_ms, args.max_lead_secs):
                continue
            out = amount_trigger_row(event, args.spot_race_dir, args.futures_depth_dir, args.notional_usd, args.min_edge_bp, now_ms, args.futures_mark_dir)
            recheck_ms = int(time.time() * 1000.0)
            if not event_still_current(args.calendar_path, key, event, args.min_ex_date, recheck_ms):
                print(json.dumps({"symbol": event.get("symbol"), "ex_date": key[1], "status": "issuer_amount_superseded_before_freeze"}), flush=True)
                continue
            append_row(args.out, out)
            print(json.dumps({"symbol": out.get("symbol"), "ex_date": key[1], "status": out.get("status"), "edge": out.get("expected_net_edge_bp")}), flush=True)
            seen.add(key)
        if args.once:
            return 0
        time.sleep(max(1.0, float(args.interval_secs)))


if __name__ == "__main__":
    sys.exit(main())
