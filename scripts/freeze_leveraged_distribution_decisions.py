"""Freeze immutable leveraged-distribution carry decisions under the v1 policy."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_distribution_policy import basis_bp, distribution_net70_bp, expected_edge_bp, mid_quote, spread_bp
from scripts.replay_leveraged_distribution_shadow import (
    iso_ms,
    latest_amount_row,
    load_perp_marks,
    load_perp_quotes,
    load_spot_depths,
    load_spot_quotes,
    depth_vwap,
    nearest_depth,
    parse_ms,
    read_jsonl,
)

FIXED_ROUNDTRIP_FEE_BP = 28.0
SAFETY_MARGIN_BP = 10.0
MAX_POSITIONS_PER_EX_DATE = 3
MAX_STRUCTURAL_ONLY_PER_EX_DATE = 1
NOTIONAL_USD_PER_LEG = 1000.0
POLICY_NAME = "leveraged_distribution_event_carry_v1_4_snapshot_clock_gated"
DECISION_HOURS_BEFORE_REFERENCE = 2.0
# bookTicker is event-driven: no update means the best quote is unchanged, not necessarily stale.
BOOKQUOTE_MAX_AGE_MS = 120_000
BOOKQUOTE_SYNC_MAX_GAP_MS = 120_000
PERP_DEPTH_TAIL_BYTES = 2_000_000




def decision_time_ms(freeze: dict) -> int:
    reference_ms = parse_ms(freeze["reference_time_utc"])
    anchor_ms = reference_ms
    try:
        ex_date = datetime.fromisoformat(str(freeze.get("ex_date"))).date()
        reference_dt = datetime.fromtimestamp(reference_ms / 1000, tz=timezone.utc)
        if ex_date == reference_dt.date():
            midnight_ms = int(datetime.combine(ex_date, datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1000)
            anchor_ms = min(reference_ms, midnight_ms)
    except (TypeError, ValueError):
        pass
    return anchor_ms - int(DECISION_HOURS_BEFORE_REFERENCE * 3_600_000)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def latest_before(rows: list[dict], target_ms: int, max_age_ms: int = 10_000) -> dict | None:
    before = [row for row in rows if int(row["recv_ms"]) <= int(target_ms)]
    if not before:
        return None
    row = before[-1]
    return row if target_ms - int(row["recv_ms"]) <= max_age_ms else None


def latest_mark_before(rows: list[dict], target_ms: int, max_age_ms: int = 60_000) -> dict | None:
    return latest_before(rows, target_ms, max_age_ms)


def latest_forecast_row(rows: list[dict], symbol: str, ex_date: str, asof_ms: int) -> dict | None:
    candidates = []
    for row in rows:
        if row.get("freeze_type") not in {"leveraged_distribution_amount_forecast", "leveraged_distribution_ensemble_forecast"}:
            continue
        if str(row.get("symbol") or "").upper() != symbol or str(row.get("ex_date")) != ex_date:
            continue
        try:
            freeze_ms = parse_ms(row.get("freeze_utc"))
        except Exception:
            continue
        if freeze_ms <= asof_ms:
            priority = 1 if row.get("freeze_type") == "leveraged_distribution_ensemble_forecast" else 0
            candidates.append((freeze_ms, priority, row))
    return None if not candidates else sorted(candidates, key=lambda item: (item[0], item[1]))[-1][2]


def latest_multiplier_item(snapshot_rows: list[dict], symbol: str, asof_ms: int) -> dict | None:
    """Latest point-in-time ERC-8056 symbol state knowable at asof."""
    best = None
    best_ms = None
    for row in snapshot_rows:
        try:
            captured_ms = int(row.get("captured_ms") or parse_ms(row.get("captured_utc")))
        except Exception:
            continue
        if captured_ms > int(asof_ms):
            continue
        item = (row.get("symbols") or {}).get(symbol)
        if item is None:
            continue
        if best_ms is None or captured_ms >= best_ms:
            best = item
            best_ms = captured_ms
    return best


def pending_multiplier_net_bp(snapshot_rows: list[dict], symbol: str, entry_ms: int, exit_ms: int) -> tuple[float | None, dict]:
    """Positive scheduled multiplier yield visible before entry and effective before exit.

    `newUIMultiplier`/the pending struct are absolute cumulative multipliers, so the
    incremental event yield is `pending/current - 1`.  A negative split adjustment is
    never treated as distribution income.
    """
    item = latest_multiplier_item(snapshot_rows, symbol, entry_ms)
    if not item:
        return None, {"status": "missing_pre_decision_multiplier_snapshot"}
    try:
        current = float(item.get("ui_multiplier"))
        pending = float(item.get("pending_multiplier"))
        effective_ms = int(float(item.get("pending_effective_at_unix")) * 1000)
    except (TypeError, ValueError):
        return None, {"status": "no_positive_pending_multiplier_visible"}
    detail = {
        "status": "pending_multiplier_visible",
        "captured_ui_multiplier": current,
        "pending_multiplier": pending,
        "pending_effective_at_utc": item.get("pending_effective_at_utc"),
        "contract": item.get("contract"),
    }
    if current <= 0.0 or pending <= current or not (int(entry_ms) < effective_ms <= int(exit_ms)):
        return None, {**detail, "status": "pending_multiplier_not_positive_within_holding_window"}
    return (pending / current - 1.0) * 10_000.0, detail


def latest_perp_depth_before(directory: Path | None, symbol: str, target_ms: int, max_age_ms: int) -> dict | None:
    """Latest causal futures depth20 row, reading only a small tail of the tape.

    The depth stream is high-frequency, so full-file scans at decision time would be
    unnecessarily expensive.  Depth rows are large enough that a 2 MiB tail normally
    contains many snapshots; fail closed if none is causal.
    """
    if directory is None:
        return None
    cursor = datetime.fromtimestamp(target_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    candidates = []
    for hours_back in (0, 1):
        hour = cursor - timedelta(hours=hours_back)
        path = directory / f"binance_execution_stream_{hour:%Y%m%d_%H}.jsonl"
        if path.exists():
            candidates.append(path)
    for path in candidates:
        try:
            with path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - PERP_DEPTH_TAIL_BYTES))
                lines = handle.read().decode(errors="ignore").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") != "depthUpdate" or row.get("symbol") != symbol:
                continue
            try:
                recv_ms = int(row.get("recv_ms") or parse_ms(row.get("recv_utc")))
            except (TypeError, ValueError):
                continue
            if recv_ms > int(target_ms):
                continue
            if int(target_ms) - recv_ms > int(max_age_ms):
                return None
            data = row.get("data") or {}
            try:
                bids = [(float(price), float(qty)) for price, qty in data.get("b") or []]
                asks = [(float(price), float(qty)) for price, qty in data.get("a") or []]
            except (TypeError, ValueError):
                return None
            return {"recv_ms": recv_ms, "bids": bids, "asks": asks}
    return None


def underlying_calendar_ex_date(freeze: dict) -> str | None:
    """Ex-date/record date embedded in the captured issuer or venue evidence."""
    for key in ("calendar_event_latest_at_freeze", "calendar_event_first_capture"):
        row = freeze.get(key) or {}
        value = row.get("ex_date")
        if value:
            return str(value)
    return None


def delayed_activation_after_record_date(freeze: dict) -> bool:
    underlying = underlying_calendar_ex_date(freeze)
    return bool(underlying and underlying != str(freeze.get("ex_date")))


def multiplier_adjustment_ms(freeze: dict) -> int | None:
    for key in ("calendar_event_latest_at_freeze", "calendar_event_first_capture"):
        value = (freeze.get(key) or {}).get("multiplier_adjustment_time_utc")
        if value:
            try:
                return parse_ms(value)
            except (TypeError, ValueError):
                return None
    return None


def point_in_time_multiplier_adjustment_ms(calendar_rows: list[dict], symbol: str, ex_date: str, asof_ms: int) -> tuple[int | None, str | None]:
    """Latest adjustment time knowable at decision time from forward calendar capture."""
    best_value = None
    best_captured = -1
    for row in calendar_rows:
        if str(row.get("symbol") or "").upper() != symbol or str(row.get("ex_date")) != ex_date:
            continue
        value = row.get("multiplier_adjustment_time_utc")
        if not value:
            continue
        try:
            captured_ms = parse_ms(row.get("captured_utc"))
            adjustment_ms = parse_ms(value)
        except (TypeError, ValueError):
            continue
        if captured_ms <= int(asof_ms) and captured_ms >= best_captured:
            best_captured = captured_ms
            best_value = (adjustment_ms, str(value))
    return best_value if best_value is not None else (None, None)


def candidate_row(
    freeze: dict,
    calendar_rows: list[dict],
    forecast_rows: list[dict],
    futures_dir: Path,
    spot_dir: Path,
    decision_ms: int,
    multiplier_rows: list[dict] | None = None,
    perp_depth_dir: Path | None = None,
) -> dict:
    symbol = str(freeze["symbol"]).upper()
    perp_symbol = str(freeze.get("perp_symbol") or f"{symbol}USDT")
    start_ms = decision_ms - 15 * 60_000
    end_ms = decision_ms + 15 * 60_000
    spots = load_spot_quotes(spot_dir, symbol, start_ms, end_ms)
    perps = load_perp_quotes(futures_dir, perp_symbol, start_ms, end_ms)
    marks = load_perp_marks(futures_dir, perp_symbol, start_ms, end_ms)
    depths = load_spot_depths(spot_dir, symbol, start_ms, end_ms)
    spot = latest_before(spots, decision_ms, BOOKQUOTE_MAX_AGE_MS)
    perp = latest_before(perps, decision_ms, BOOKQUOTE_MAX_AGE_MS)
    mark = latest_mark_before(marks, decision_ms)
    base = {
        "event_key": freeze.get("event_key"),
        "symbol": symbol,
        "spot_symbol": freeze.get("spot_symbol"),
        "perp_symbol": perp_symbol,
        "ex_date": freeze.get("ex_date"),
        "reference_time_utc": freeze.get("reference_time_utc"),
        "decision_time_utc": iso_ms(decision_ms),
        "exit_time_utc": iso_ms(decision_ms + 24 * 3_600_000),
    }
    if spot is None or perp is None or mark is None:
        return {**base, "decision": "cash", "status": "missing_pre_decision_quote_or_funding", "fail_closed": True}
    sync_gap_ms = abs(int(spot["recv_ms"]) - int(perp["recv_ms"]))
    if sync_gap_ms > BOOKQUOTE_SYNC_MAX_GAP_MS:
        return {**base, "decision": "cash", "status": "pre_decision_quotes_not_synchronized", "sync_gap_ms": sync_gap_ms, "fail_closed": True}
    spot_mid = mid_quote(spot)
    perp_mid = mid_quote(perp)
    spot_spread = spread_bp(spot)
    perp_spread = spread_bp(perp)
    basis = basis_bp(spot, perp)
    if spot_mid is None or perp_mid is None or spot_spread is None or perp_spread is None or basis is None:
        return {**base, "decision": "cash", "status": "invalid_pre_decision_quotes", "fail_closed": True}
    depth = nearest_depth(depths, decision_ms, BOOKQUOTE_MAX_AGE_MS)
    depth_impact, depth_status, depth_detail = visible_depth_impact_cost_bp(depth, spot, NOTIONAL_USD_PER_LEG)
    if depth_status is not None:
        return {**base, "decision": "cash", "status": depth_status, "fail_closed": True, **depth_detail}
    perp_depth = latest_perp_depth_before(perp_depth_dir, perp_symbol, decision_ms, BOOKQUOTE_MAX_AGE_MS)
    perp_depth_impact, perp_depth_status, perp_depth_detail = visible_perp_depth_impact_cost_bp(
        perp_depth, perp, NOTIONAL_USD_PER_LEG
    )
    if perp_depth_status is not None:
        return {**base, "decision": "cash", "status": perp_depth_status, "fail_closed": True, **perp_depth_detail}
    amount_row = latest_amount_row(calendar_rows, symbol, str(freeze.get("ex_date")), decision_ms)
    forecast_row = latest_forecast_row(forecast_rows, symbol, str(freeze.get("ex_date")), decision_ms)
    net70_bp, amount_basis = distribution_net70_bp(amount_row, forecast_row, spot_mid)
    exact_pending_bp, pending_detail = pending_multiplier_net_bp(
        multiplier_rows or [], symbol, decision_ms, decision_ms + 24 * 3_600_000
    )
    if exact_pending_bp is not None:
        net70_bp = exact_pending_bp
        amount_basis = "point_in_time_pending_multiplier"
    visible_spread_cost = spot_spread + perp_spread
    visible_execution_cost = visible_spread_cost + float(depth_impact or 0.0) + float(perp_depth_impact or 0.0)
    edge = expected_edge_bp(
        net70_bp,
        visible_execution_cost,
        basis,
        float(mark.get("rate") or 0.0),
        fixed_roundtrip_fee_bp=FIXED_ROUNDTRIP_FEE_BP,
        safety_margin_bp=SAFETY_MARGIN_BP,
    )
    return {
        **base,
        "status": "evaluated",
        "decision": "candidate",
        "notional_usd_per_leg": NOTIONAL_USD_PER_LEG,
        "position": "long_bstock_short_binance_perp",
        "input_quote_age_ms": {
            "spot": decision_ms - int(spot["recv_ms"]),
            "perp": decision_ms - int(perp["recv_ms"]),
            "mark": decision_ms - int(mark["recv_ms"]),
        },
        "sync_gap_ms": sync_gap_ms,
        "spot_mid": spot_mid,
        "perp_mid": perp_mid,
        "spot_spread_bp": spot_spread,
        "perp_spread_bp": perp_spread,
        "visible_spread_cost_bp": visible_spread_cost,
        "visible_depth_impact_cost_bp": depth_impact,
        "visible_perp_depth_impact_cost_bp": perp_depth_impact,
        "visible_execution_cost_bp": visible_execution_cost,
        **depth_detail,
        **perp_depth_detail,
        "entry_basis_bp": basis,
        "latest_funding_rate": float(mark.get("rate") or 0.0),
        "latest_funding_rate_recv_utc": iso_ms(int(mark["recv_ms"])),
        "net70_distribution_bp": net70_bp,
        "amount_basis": amount_basis,
        "pending_multiplier_evidence": pending_detail,
        "amount_row_used": amount_row,
        "forecast_row_used": None if forecast_row is None else {
            "freeze_utc": forecast_row.get("freeze_utc"),
            "model": forecast_row.get("model"),
            "forecast_distribution_yield_bp": forecast_row.get("forecast_distribution_yield_bp"),
            "net_70pct_forecast_yield_bp": forecast_row.get("net_70pct_forecast_yield_bp"),
            "ensemble_mode": forecast_row.get("ensemble_mode"),
            "confidence": forecast_row.get("confidence"),
        },
        **edge,
    }


def visible_depth_impact_cost_bp(depth: dict | None, spot: dict, notional_usd: float) -> tuple[float | None, str | None, dict]:
    """Additional round-trip cost from visible depth beyond top-of-book spread."""
    if depth is None:
        return None, "missing_pre_decision_spot_depth", {}
    ask = depth_vwap(depth.get("asks") or [], float(notional_usd))
    bid = depth_vwap(depth.get("bids") or [], float(notional_usd))
    detail = {
        "spot_depth_ask_vwap": ask.get("vwap"),
        "spot_depth_bid_vwap": bid.get("vwap"),
        "spot_depth_ask_levels_used": ask.get("levels_used"),
        "spot_depth_bid_levels_used": bid.get("levels_used"),
        "spot_depth_complete": bool(ask.get("complete") and bid.get("complete")),
    }
    if not ask.get("complete") or not bid.get("complete") or not ask.get("vwap") or not bid.get("vwap"):
        return None, "insufficient_visible_spot_depth", detail
    try:
        entry_cost = max(0.0, (float(ask["vwap"]) / float(spot["ask"]) - 1.0) * 10_000.0)
        exit_cost = max(0.0, (float(spot["bid"]) / float(bid["vwap"]) - 1.0) * 10_000.0)
    except (KeyError, TypeError, ZeroDivisionError):
        return None, "invalid_pre_decision_spot_depth", detail
    return entry_cost + exit_cost, None, detail


def visible_perp_depth_impact_cost_bp(depth: dict | None, perp: dict, notional_usd: float) -> tuple[float | None, str | None, dict]:
    """Additional visible-depth cost for short entry at bids and buyback at asks."""
    if depth is None:
        return None, "missing_pre_decision_perp_depth", {}
    bids = depth_vwap(depth.get("bids") or [], float(notional_usd))
    asks = depth_vwap(depth.get("asks") or [], float(notional_usd))
    detail = {
        "perp_depth_bid_vwap": bids.get("vwap"),
        "perp_depth_ask_vwap": asks.get("vwap"),
        "perp_depth_bid_levels_used": bids.get("levels_used"),
        "perp_depth_ask_levels_used": asks.get("levels_used"),
        "perp_depth_complete": bool(bids.get("complete") and asks.get("complete")),
    }
    if not bids.get("complete") or not asks.get("complete") or not bids.get("vwap") or not asks.get("vwap"):
        return None, "insufficient_visible_perp_depth", detail
    try:
        entry_cost = max(0.0, (float(perp["bid"]) / float(bids["vwap"]) - 1.0) * 10_000.0)
        exit_cost = max(0.0, (float(asks["vwap"]) / float(perp["ask"]) - 1.0) * 10_000.0)
    except (KeyError, TypeError, ZeroDivisionError):
        return None, "invalid_pre_decision_perp_depth", detail
    return entry_cost + exit_cost, None, detail


def is_structural_only_forecast(row: dict) -> bool:
    forecast = row.get("forecast_row_used") or {}
    return str(forecast.get("ensemble_mode") or "").startswith("structural_only")


def select_positive_candidates(
    positive: list[dict],
    max_positions: int = MAX_POSITIONS_PER_EX_DATE,
    max_structural_only: int = MAX_STRUCTURAL_ONLY_PER_EX_DATE,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Rank positive edges while capping unvalidated structural-only experiments."""
    accepted = set()
    structural_capped = set()
    structural_count = 0
    for row in positive:
        key = (str(row["event_key"]), str(row["decision_time_utc"]))
        structural_only = is_structural_only_forecast(row)
        if structural_only and structural_count >= max_structural_only:
            structural_capped.add(key)
            continue
        if len(accepted) >= max_positions:
            break
        accepted.add(key)
        structural_count += int(structural_only)
    return accepted, structural_capped


def existing_keys(path: Path) -> set[tuple[str, str]]:
    keys = set()
    for row in read_jsonl(path):
        if row.get("freeze_type") == "leveraged_distribution_policy_decision":
            keys.add((str(row.get("event_key")), str(row.get("decision_time_utc"))))
    return keys


def freeze_decisions(
    shadow_rows: list[dict],
    calendar_rows: list[dict],
    forecast_rows: list[dict],
    futures_dir: Path,
    spot_dir: Path,
    ex_date: str,
    now_ms: int | None = None,
    multiplier_rows: list[dict] | None = None,
    perp_depth_dir: Path | None = None,
) -> list[dict]:
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    selected: dict[tuple[str, str], tuple[int, dict]] = {}
    for freeze in shadow_rows:
        if freeze.get("freeze_type") != "leveraged_distribution_announcement_reaction_shadow":
            continue
        if str(freeze.get("ex_date")) != ex_date:
            continue
        decision_ms = decision_time_ms(freeze)
        if now_ms < decision_ms:
            continue
        try:
            frozen_ms = parse_ms(freeze.get("freeze_utc"))
        except (TypeError, ValueError):
            frozen_ms = None
        if frozen_ms is not None and frozen_ms > decision_ms:
            continue
        dedupe_key = (str(freeze.get("symbol") or "").upper(), iso_ms(decision_ms))
        previous = selected.get(dedupe_key)
        if previous is None or int(frozen_ms or 0) >= previous[0]:
            selected[dedupe_key] = (int(frozen_ms or 0), freeze)
    rows = [(item[1], decision_time_ms(item[1])) for item in selected.values()]
    candidates = []
    for freeze, decision_ms in rows:
        exit_ms = decision_ms + 24 * 3_600_000
        embedded_adjustment_ms = multiplier_adjustment_ms(freeze)
        live_adjustment_ms, live_adjustment_utc = point_in_time_multiplier_adjustment_ms(
            calendar_rows, str(freeze.get("symbol") or "").upper(), str(freeze.get("ex_date")), decision_ms
        )
        adjustment_ms = live_adjustment_ms if live_adjustment_ms is not None else embedded_adjustment_ms
        if adjustment_ms is not None and adjustment_ms > exit_ms:
            candidates.append({
                "event_key": freeze.get("event_key"),
                "symbol": str(freeze.get("symbol") or "").upper(),
                "spot_symbol": freeze.get("spot_symbol"),
                "perp_symbol": str(freeze.get("perp_symbol") or f"{str(freeze.get('symbol') or '').upper()}USDT"),
                "ex_date": freeze.get("ex_date"),
                "underlying_calendar_ex_date": underlying_calendar_ex_date(freeze),
                "reference_time_utc": freeze.get("reference_time_utc"),
                "multiplier_adjustment_time_utc": live_adjustment_utc or (freeze.get("calendar_event_latest_at_freeze") or {}).get("multiplier_adjustment_time_utc"),
                "multiplier_adjustment_evidence": "point_in_time_calendar" if live_adjustment_ms is not None else "immutable_shadow_freeze",
                "decision_time_utc": iso_ms(decision_ms),
                "exit_time_utc": iso_ms(exit_ms),
                "decision": "cash",
                "status": "multiplier_activation_after_policy_exit",
                "fail_closed": True,
            })
            continue
        if delayed_activation_after_record_date(freeze):
            candidates.append({
                "event_key": freeze.get("event_key"),
                "symbol": str(freeze.get("symbol") or "").upper(),
                "spot_symbol": freeze.get("spot_symbol"),
                "perp_symbol": str(freeze.get("perp_symbol") or f"{str(freeze.get('symbol') or '').upper()}USDT"),
                "ex_date": freeze.get("ex_date"),
                "underlying_calendar_ex_date": underlying_calendar_ex_date(freeze),
                "reference_time_utc": freeze.get("reference_time_utc"),
                "decision_time_utc": iso_ms(decision_ms),
                "exit_time_utc": iso_ms(exit_ms),
                "decision": "cash",
                "status": "activation_after_record_date_not_carry_eligible",
                "fail_closed": True,
            })
            continue
        candidates.append(candidate_row(freeze, calendar_rows, forecast_rows, futures_dir, spot_dir, decision_ms, multiplier_rows, perp_depth_dir))
    positive = [row for row in candidates if row.get("status") == "evaluated" and float(row.get("expected_net_edge_bp") or 0.0) > 0.0]
    positive.sort(key=lambda row: float(row.get("expected_net_edge_bp")), reverse=True)
    accepted, structural_capped = select_positive_candidates(positive)
    out = []
    for row in candidates:
        key = (row["event_key"], row["decision_time_utc"])
        if row.get("status") != "evaluated":
            decision = "cash"
            reason = row.get("status")
        elif key in accepted:
            decision = "enter"
            reason = "positive_edge_ranked_within_max_positions"
        elif key in structural_capped:
            decision = "cash"
            reason = "positive_edge_but_structural_only_cap"
        elif float(row.get("expected_net_edge_bp") or 0.0) > 0.0:
            decision = "cash"
            reason = "positive_edge_but_ranked_below_max_positions"
        else:
            decision = "cash"
            reason = "nonpositive_expected_net_edge"
        out.append({
            "freeze_type": "leveraged_distribution_policy_decision",
            "policy_name": POLICY_NAME,
            "research_only": True,
            "live_trading_authorized": False,
            "freeze_utc": utc_now(),
            **row,
            "decision": decision,
            "decision_reason": reason,
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shadow-freeze-path", type=Path, required=True)
    parser.add_argument("--calendar-paths", nargs="+", required=True)
    parser.add_argument("--forecast-path", type=Path, required=True)
    parser.add_argument("--futures-dir", type=Path, required=True)
    parser.add_argument("--spot-dir", type=Path, required=True)
    parser.add_argument("--multiplier-snapshot-path", type=Path)
    parser.add_argument("--perp-depth-dir", type=Path)
    parser.add_argument("--ex-date", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asof-utc", default=None, help="testing/backfill override; normal operation uses current time")
    args = parser.parse_args()
    now_ms = parse_ms(args.asof_utc) if args.asof_utc else int(time.time() * 1000)
    shadow_rows = read_jsonl(args.shadow_freeze_path)
    calendar_rows = []
    for path in args.calendar_paths:
        calendar_rows.extend(read_jsonl(Path(path)))
    forecast_rows = read_jsonl(args.forecast_path)
    existing = existing_keys(args.out)
    due_keys = set()
    for freeze in shadow_rows:
        if freeze.get("freeze_type") != "leveraged_distribution_announcement_reaction_shadow":
            continue
        if str(freeze.get("ex_date")) != args.ex_date:
            continue
        try:
            decision_ms = decision_time_ms(freeze)
        except Exception:
            continue
        if now_ms >= decision_ms:
            due_keys.add((str(freeze.get("event_key")), iso_ms(decision_ms)))
    if due_keys and due_keys.issubset(existing):
        print(json.dumps({"evaluated": 0, "new_rows": 0, "entered": 0, "skipped_existing_decisions": len(due_keys)}))
        return 0
    multiplier_rows = read_jsonl(args.multiplier_snapshot_path) if args.multiplier_snapshot_path else []
    rows = freeze_decisions(
        shadow_rows, calendar_rows, forecast_rows, args.futures_dir, args.spot_dir, args.ex_date, now_ms, multiplier_rows, args.perp_depth_dir
    )
    new_rows = [row for row in rows if (str(row.get("event_key")), str(row.get("decision_time_utc"))) not in existing]
    if new_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"evaluated": len(rows), "new_rows": len(new_rows), "entered": sum(row.get("decision") == "enter" for row in rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
