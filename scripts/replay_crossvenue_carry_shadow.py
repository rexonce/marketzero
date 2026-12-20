"""Replay frozen research-only OKX/Hyperliquid cross-venue carry shadows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.analyze_crossvenue_forward_snapshots import base_fee_roundtrip_bps

SNAPSHOT_TOLERANCE = pd.Timedelta(minutes=10)


def as_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def load_snapshots(path: Path) -> pd.DataFrame:
    rows = []
    for payload in read_jsonl(path):
        ts = as_utc(payload.get("ts"))
        for asset in payload.get("assets", []):
            row = {"ts": ts, "symbol": asset.get("symbol")}
            for key in [
                "okx_mid", "hl_mid", "cross_basis_bps", "okx_hl_instant_spread_ann", "hl_last_settled_funding_1h", "hl_last_funding_time_ms",
                "okx_settled_funding_8h", "okx_funding_time_ms",
            ]:
                row[key] = pd.to_numeric(asset.get(key), errors="coerce")
            row["okx_settlement_state"] = asset.get("okx_settlement_state")
            row["hl_growth_mode"] = asset.get("hl_growth_mode")
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.dropna(subset=["ts", "symbol"]).drop_duplicates(["ts", "symbol"], keep="last").sort_values(["symbol", "ts"])


def first_after(frame: pd.DataFrame, target: pd.Timestamp, tolerance: pd.Timedelta = SNAPSHOT_TOLERANCE) -> pd.Series | None:
    after = frame.loc[frame["ts"] >= target]
    if after.empty:
        return None
    row = after.iloc[0]
    if row["ts"] - target > tolerance:
        return None
    return row


def latest_at_or_before(frame: pd.DataFrame, target: pd.Timestamp, tolerance: pd.Timedelta = SNAPSHOT_TOLERANCE) -> pd.Series | None:
    before = frame.loc[frame["ts"] <= target]
    if before.empty:
        return None
    row = before.iloc[-1]
    if target - row["ts"] > tolerance:
        return None
    return row



def funding_spread_exit_row(frame: pd.DataFrame, direction: str, entry_ts: pd.Timestamp, end_ts: pd.Timestamp, policy: dict) -> tuple[pd.Series | None, dict]:
    """Locate the pre-specified causal funding-spread exit, including execution delay."""
    if str(policy.get("type")) != "instant_funding_spread_sign":
        return None, {"applied": False, "reason": "unsupported policy"}
    try:
        threshold = float(policy.get("exit_spread_threshold_ann", 0.0))
        confirmations = max(1, int(policy.get("confirmations", 2)))
        delay = max(0, int(policy.get("execution_delay_snapshots", 1)))
    except (TypeError, ValueError):
        return None, {"applied": False, "reason": "invalid policy parameters"}
    rows = frame.loc[(frame["ts"] > entry_ts) & (frame["ts"] <= end_ts)].sort_values("ts").reset_index(drop=True)
    adverse_count = 0
    for index, row in rows.iterrows():
        spread = pd.to_numeric(pd.Series([row.get("okx_hl_instant_spread_ann")]), errors="coerce").iloc[0]
        if not np.isfinite(spread):
            continue
        net_carry = -float(spread) if direction == "long_okx_short_hl" else float(spread)
        if net_carry <= threshold:
            adverse_count += 1
        else:
            adverse_count = 0
        if adverse_count >= confirmations:
            first_exit_index = min(int(index) + delay, len(rows) - 1)
            exit_row = None
            for exit_index in range(first_exit_index, len(rows)):
                candidate = rows.iloc[exit_index]
                try:
                    priced = float(candidate.get("okx_mid")) > 0.0 and float(candidate.get("hl_mid")) > 0.0
                except (TypeError, ValueError):
                    priced = False
                if priced:
                    exit_row = candidate
                    break
            if exit_row is None:
                return None, {"applied": True, "triggered": True, "unpriced_exit": True, "trigger_ts": str(row["ts"]), "trigger_spread_ann": float(spread)}
            info = {
                "applied": True,
                "triggered": True,
                "trigger_ts": str(row["ts"]),
                "trigger_spread_ann": float(spread),
                "exit_reason": "instant funding spread sign reversal",
                "confirmations": confirmations,
                "execution_delay_snapshots": delay,
            }
            return exit_row, info
    return None, {"applied": True, "triggered": False, "confirmations": confirmations, "execution_delay_snapshots": delay}

def load_okx_funding(root: Path, symbol: str) -> pd.DataFrame:
    for directory in ["okx_equity_commodity_funding_full", "okx_equity_commodity_funding", "okx_funding"]:
        path = root / directory / f"{symbol.lower()}_funding.csv"
        if path.exists():
            frame = pd.read_csv(path)
            frame["time"] = pd.to_datetime(frame["calc_time"], utc=True)
            frame["funding_rate"] = pd.to_numeric(frame["last_funding_rate"], errors="coerce")
            return frame.dropna(subset=["time", "funding_rate"]).drop_duplicates("time", keep="last").sort_values("time")
    return pd.DataFrame(columns=["time", "funding_rate"])


def load_embedded_hl_funding(frame: pd.DataFrame) -> pd.DataFrame:
    """Realized Hyperliquid settlements embedded in forward snapshots."""
    required = {"hl_last_funding_time_ms", "hl_last_settled_funding_1h"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(columns=["time", "funding_rate"])
    rows = frame.dropna(subset=["hl_last_funding_time_ms", "hl_last_settled_funding_1h"]).copy()
    if rows.empty:
        return pd.DataFrame(columns=["time", "funding_rate"])
    rows["time"] = pd.to_datetime(rows["hl_last_funding_time_ms"], unit="ms", utc=True)
    rows["funding_rate"] = pd.to_numeric(rows["hl_last_settled_funding_1h"], errors="coerce")
    return rows.dropna(subset=["time", "funding_rate"]).drop_duplicates("time", keep="last").sort_values("time")[["time", "funding_rate"]]


def load_embedded_okx_funding(frame: pd.DataFrame) -> pd.DataFrame:
    """Infer OKX settlements from funding-time transitions in forward snapshots.

    OKX exposes the most recent settled rate but not its timestamp in the live
    endpoint. When the next-settlement clock moves forward, the settled rate
    visible after that transition corresponds to the prior clock target.
    """
    required = {"okx_funding_time_ms", "okx_settled_funding_8h"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(columns=["time", "funding_rate"])
    rows = frame.dropna(subset=["okx_funding_time_ms"]).sort_values("ts").copy()
    events = {}
    previous_target = None
    pending_settlement_target = None
    for row in rows.itertuples():
        target = int(row.okx_funding_time_ms)
        if previous_target is not None and target > previous_target:
            # The live endpoint exposes only the latest settled rate. A jump of
            # one normal funding interval can be attributed causally to the
            # preceding target; larger recorder gaps may skip settlements and
            # would misdate that latest rate if we inferred anything at all.
            if target - previous_target <= 8 * 3_600_000 + 60_000:
                pending_settlement_target = previous_target
        if pending_settlement_target is not None and target > pending_settlement_target:
            try:
                rate = float(row.okx_settled_funding_8h)
            except (TypeError, ValueError):
                rate = np.nan
            if np.isfinite(rate) and str(row.okx_settlement_state) == "settled":
                events[pd.to_datetime(pending_settlement_target, unit="ms", utc=True)] = rate
                pending_settlement_target = None
        previous_target = target
    return pd.DataFrame({"time": list(events), "funding_rate": list(events.values())}).sort_values("time") if events else pd.DataFrame(columns=["time", "funding_rate"])


def merge_funding_frames(primary: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    rows = pd.concat([fallback, primary], ignore_index=True)
    if rows.empty:
        return pd.DataFrame(columns=["time", "funding_rate"])
    return rows.dropna(subset=["time", "funding_rate"]).drop_duplicates("time", keep="last").sort_values("time")


def load_hl_funding(root: Path, base: str) -> pd.DataFrame:
    path = root / "hyperliquid_funding" / f"xyz_{base.lower()}_funding.csv"
    if not path.exists():
        return pd.DataFrame(columns=["time", "funding_rate"])
    frame = pd.read_csv(path)
    frame["time"] = pd.to_datetime(frame["time"], format="mixed", utc=True, errors="coerce")
    frame["funding_rate"] = pd.to_numeric(frame.get("funding_rate", frame.get("fundingRate")), errors="coerce")
    return frame.dropna(subset=["time", "funding_rate"]).drop_duplicates("time", keep="last").sort_values("time")


def settlement_times(start: pd.Timestamp, end: pd.Timestamp, interval_hours: int) -> list[pd.Timestamp]:
    interval = pd.Timedelta(hours=interval_hours)
    first = (pd.Timestamp(start).floor(interval) + interval)
    if first <= start:
        first += interval
    out = []
    cursor = first
    while cursor <= end:
        out.append(cursor)
        cursor += interval
    return out


def funding_events(
    frame: pd.DataFrame,
    funding: pd.DataFrame,
    venue: str,
    entry_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    quantity: float,
    position_sign: float,
    interval_hours: int,
) -> tuple[float, list[dict], list[str]]:
    """Exact positive-rate convention: longs pay positive funding, shorts receive it.

    position_sign is +1 for long and -1 for short, so cash uses ``-position_sign``.
    """
    cash = 0.0
    rows = []
    missing = []
    for ts in settlement_times(entry_ts, end_ts, interval_hours):
        match = funding.loc[funding["time"] == ts]
        if match.empty:
            # Exchange timestamps can include small milliseconds. Treat rows within
            # two seconds as the same settlement, but never invent missing funding.
            near = funding.loc[(funding["time"] >= ts - pd.Timedelta(seconds=2)) & (funding["time"] <= ts + pd.Timedelta(seconds=2))]
            match = near.tail(1)
        if match.empty:
            missing.append(str(ts))
            continue
        mark_row = latest_at_or_before(frame, ts)
        if mark_row is None:
            missing.append(str(ts) + ":mark")
            continue
        price_key = "okx_mid" if venue == "okx" else "hl_mid"
        mark = float(mark_row[price_key])
        if not np.isfinite(mark) or mark <= 0.0:
            missing.append(str(ts) + ":mark")
            continue
        rate = float(match.iloc[-1]["funding_rate"])
        event_cash = -float(position_sign) * quantity * mark * rate
        cash += event_cash
        rows.append({"venue": venue, "settlement_utc": str(ts), "rate": rate, "mark": mark, "cash": event_cash})
    return cash, rows, missing


def replay_decision(decision: dict, snapshots: pd.DataFrame, root: Path, end: pd.Timestamp | None = None) -> dict:
    boundary = as_utc(decision["decision_boundary"])
    positions = decision.get("positions") or {}
    requested_end = as_utc(end) if end else None
    rows_out = []
    position_errors = []
    portfolio_price = 0.0
    portfolio_funding = 0.0
    portfolio_visible_cost_bp = 0.0
    cost_missing = []
    diagnostics = {
        str(row.get("symbol")): row
        for row in ((decision.get("selection_meta") or {}).get("diagnostics") or [])
        if row.get("symbol")
    }
    all_missing = []

    def reject_position(symbol: str, reason: str) -> None:
        rows_out.append({"symbol": symbol, "error": reason})
        position_errors.append(f"{symbol}:{reason}")

    for symbol, position in sorted(positions.items()):
        okx_symbol = f"{symbol.upper()}USDT"
        frame = snapshots.loc[snapshots["symbol"] == okx_symbol].copy()
        if frame.empty:
            reject_position(symbol, "no snapshots")
            continue
        entry_row = first_after(frame, boundary)
        if entry_row is None:
            reject_position(symbol, "no causal entry snapshot")
            continue
        entry_ts = as_utc(entry_row["ts"])
        if requested_end is not None and entry_ts > requested_end:
            reject_position(symbol, "entry after replay cutoff")
            continue
        end_ts = min(requested_end, as_utc(frame["ts"].max())) if requested_end is not None else as_utc(frame["ts"].max())
        final_row = latest_at_or_before(frame, end_ts, tolerance=pd.Timedelta(days=3650))
        if final_row is None:
            reject_position(symbol, "no final snapshot")
            continue
        end_ts = pd.Timestamp(final_row["ts"])
        weight = float(position.get("weight") or 0.0)
        direction = str(position.get("direction") or "")
        exit_policy = decision.get("exit_policy") or {}
        exit_info = {"applied": False}
        if exit_policy and direction in {"long_okx_short_hl", "short_okx_long_hl"}:
            exit_row, exit_info = funding_spread_exit_row(frame, direction, entry_ts, end_ts, exit_policy)
            if exit_row is not None and pd.Timestamp(exit_row["ts"]) < end_ts:
                final_row = exit_row
                end_ts = pd.Timestamp(final_row["ts"])
        entry_okx = float(entry_row["okx_mid"])
        entry_hl = float(entry_row["hl_mid"])
        final_okx = float(final_row["okx_mid"])
        final_hl = float(final_row["hl_mid"])
        prices = [entry_okx, entry_hl, final_okx, final_hl]
        if (
            weight <= 0.0
            or any(not np.isfinite(value) or value <= 0.0 for value in prices)
            or direction not in {"long_okx_short_hl", "short_okx_long_hl"}
        ):
            reject_position(symbol, "unsupported position or invalid entry/exit prices")
            continue
        quantity = weight / ((entry_okx + entry_hl) / 2.0)
        if direction == "long_okx_short_hl":
            price_cash = quantity * (final_okx - entry_okx) + quantity * (entry_hl - final_hl)
            okx_sign, hl_sign = 1.0, -1.0
        else:
            price_cash = quantity * (entry_okx - final_okx) + quantity * (final_hl - entry_hl)
            okx_sign, hl_sign = -1.0, 1.0
        # Archived official funding history is stronger evidence than the
        # inferred live-endpoint mapping, so it wins on timestamp conflicts.
        okx_funding = merge_funding_frames(load_okx_funding(root, okx_symbol), load_embedded_okx_funding(frame))
        hl_funding = merge_funding_frames(load_embedded_hl_funding(frame), load_hl_funding(root, symbol))
        okx_cash, okx_events, okx_missing = funding_events(frame, okx_funding, "okx", entry_ts, end_ts, quantity, okx_sign, 8)
        hl_cash, hl_events, hl_missing = funding_events(frame, hl_funding, "hl", entry_ts, end_ts, quantity, hl_sign, 1)
        funding_cash = okx_cash + hl_cash
        portfolio_price += price_cash
        portfolio_funding += funding_cash
        diagnostic = diagnostics.get(symbol) or {}
        visible_roundtrip_cost = diagnostic.get("visible_roundtrip_cost_bps")
        try:
            visible_roundtrip_cost = None if visible_roundtrip_cost is None else float(visible_roundtrip_cost)
        except (TypeError, ValueError):
            visible_roundtrip_cost = None
        frozen_taker_cost = diagnostic.get("taker_total_roundtrip_cost_bps")
        try:
            frozen_taker_cost = None if frozen_taker_cost is None else float(frozen_taker_cost)
        except (TypeError, ValueError):
            frozen_taker_cost = None
        growth_mode = entry_row.get("hl_growth_mode") or diagnostic.get("fee_mode")
        if growth_mode in {"growth", "standard_or_unknown"}:
            growth_mode = "enabled" if growth_mode == "growth" else "disabled"
        maker_fee_bp, taker_fee_bp, fee_mode = base_fee_roundtrip_bps(growth_mode)
        estimated_taker_roundtrip_cost = frozen_taker_cost
        if estimated_taker_roundtrip_cost is None and visible_roundtrip_cost is not None:
            estimated_taker_roundtrip_cost = visible_roundtrip_cost + taker_fee_bp
        if estimated_taker_roundtrip_cost is None:
            cost_missing.append(symbol)
        else:
            portfolio_visible_cost_bp += weight * estimated_taker_roundtrip_cost
        all_missing.extend([f"{symbol}:{x}" for x in okx_missing + hl_missing])
        rows_out.append({
            "symbol": symbol,
            "direction": direction,
            "weight": weight,
            "quantity": quantity,
            "entry_ts": str(entry_ts),
            "end_ts": str(end_ts),
            "entry_okx_mid": entry_okx,
            "entry_hl_mid": entry_hl,
            "final_okx_mid": final_okx,
            "final_hl_mid": final_hl,
            "price_cash": price_cash,
            "funding_cash": funding_cash,
            "total_cash": price_cash + funding_cash,
            "price_bps_of_paper_equity": price_cash * 10_000.0,
            "funding_bps_of_paper_equity": funding_cash * 10_000.0,
            "total_bps_of_paper_equity": (price_cash + funding_cash) * 10_000.0,
            "estimated_roundtrip_visible_cost_bps": visible_roundtrip_cost,
            "base_taker_fee_roundtrip_bps": taker_fee_bp,
            "base_maker_fee_roundtrip_bps": maker_fee_bp,
            "fee_mode": fee_mode,
            "estimated_taker_total_roundtrip_cost_bps": estimated_taker_roundtrip_cost,
            "estimated_cost_bps_of_paper_equity": None if estimated_taker_roundtrip_cost is None else weight * estimated_taker_roundtrip_cost,
            "entry_basis_bps": (entry_hl / entry_okx - 1.0) * 10_000.0,
            "exit_policy": exit_info,
            "final_basis_bps": (final_hl / final_okx - 1.0) * 10_000.0,
            "funding_events": okx_events + hl_events,
            "missing_funding_settlements": okx_missing + hl_missing,
            "complete": not (okx_missing or hl_missing),
        })
    return {
        "event_type": "crossvenue_carry_shadow_replay",
        "research_only": True,
        "live_trading_authorized": False,
        "decision_boundary": decision.get("decision_boundary"),
        "positions": rows_out,
        "portfolio": {
            "price_cash": portfolio_price,
            "funding_cash": portfolio_funding,
            "total_cash": portfolio_price + portfolio_funding,
            "price_bps": portfolio_price * 10_000.0,
            "funding_bps": portfolio_funding * 10_000.0,
            "total_bps": (portfolio_price + portfolio_funding) * 10_000.0,
            "estimated_taker_total_roundtrip_cost_bps": portfolio_visible_cost_bp,
            "total_bps_after_estimated_taker_cost": (portfolio_price + portfolio_funding) * 10_000.0 - portfolio_visible_cost_bp,
            "cost_complete": not cost_missing and not position_errors,
            "cost_missing_symbols": cost_missing,
            "complete": not all_missing and not position_errors,
            "missing_funding_settlements": all_missing,
            "position_errors": position_errors,
        },
        "method_note": "idealized mid-price fixed-unit replay using first snapshot at/after the frozen boundary; exact funding settlement rows are required and missing rows make the replay incomplete rather than zero; cost-adjusted output conservatively subtracts visible impact plus base-tier taker open/close fees even before the final exit",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--decision-boundary", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    decisions = read_jsonl(args.decisions)
    if args.decision_boundary:
        target_boundary = as_utc(args.decision_boundary)
        selected = [row for row in decisions if row.get("decision_boundary") and as_utc(row.get("decision_boundary")) == target_boundary]
    else:
        selected = [row for row in decisions if row.get("experiment") == "okx_hyperliquid_crossvenue_structural_funding_carry_shadow"][-1:]
    if not selected:
        raise ValueError("no matching crossvenue decision")
    result = replay_decision(selected[-1], load_snapshots(args.snapshots), args.artifact_root, pd.Timestamp(args.end) if args.end else None)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        inputs = {args.decisions.resolve(), args.snapshots.resolve()}
        for symbol in (selected[-1].get("positions") or {}):
            okx_symbol = f"{symbol.upper()}USDT"
            for directory in ["okx_equity_commodity_funding_full", "okx_equity_commodity_funding", "okx_funding"]:
                candidate = args.artifact_root / directory / f"{okx_symbol.lower()}_funding.csv"
                if candidate.exists():
                    inputs.add(candidate.resolve())
            candidate = args.artifact_root / "hyperliquid_funding" / f"xyz_{symbol.lower()}_funding.csv"
            if candidate.exists():
                inputs.add(candidate.resolve())
        if args.out.resolve() in inputs:
            raise ValueError("--out must not overwrite immutable inputs")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
