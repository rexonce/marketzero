"""Freeze a financing-aware, robust-liquidity Binance same-venue carry shadow decision."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_samevenue_carry import (
    LEVERAGED_OR_INVERSE_SYMBOLS,
    load_pair,
    load_split_events,
)


def robust_median_spot_volume(root: Path, base: str, end: pd.Timestamp, days: int = 14) -> float:
    path = root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv"
    try:
        df = pd.read_csv(path, usecols=["open_time", "quote_volume"])
        df["date"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit="ms")
        end_ms = int(end.timestamp() * 1000)
        # An hourly candle is only known once its close time has passed. This
        # matters for intrahour data-end arguments: the candle that straddles
        # the cutoff contains trades from the future.
        complete = pd.to_numeric(df["open_time"], errors="coerce") + 3_600_000 <= end_ms
        window = df[complete & (df["date"] >= end - pd.Timedelta(days=days))]
        if not len(window):
            return float("nan")
        return float(pd.to_numeric(window["quote_volume"], errors="coerce").median())
    except Exception:
        return float("nan")


def trailing_funding_annualized(panel: pd.DataFrame, end: pd.Timestamp, days: int = 7) -> tuple[float, int]:
    event_times = panel.index[panel["fund_event"].notna()] if "fund_event" in panel else pd.DatetimeIndex([])
    if not len(event_times):
        return float("nan"), 0
    diffs = pd.Series(event_times).diff().dropna()
    if len(diffs):
        cadence = diffs.median()
        # A boundary immediately before the next settlement is valid, but a gap
        # longer than one cadence means archive coverage stopped inside the
        # trailing window. Those missing settlements must not be read as zero.
        if end - event_times.max() > cadence + pd.Timedelta(minutes=1):
            return float("nan"), 0
    window = panel[(panel.index < end) & (panel.index >= end - pd.Timedelta(days=days))]
    min_rows = max(1, int(float(days) * 24.0 * 0.80))
    if len(window) < min_rows:
        return float("nan"), 0
    return float(window["fund"].mean() * 365.0 * 24.0), int((window["fund"] != 0.0).sum())


def select_financing_gated_carry(
    panels: dict[str, pd.DataFrame],
    root: Path,
    data_end: pd.Timestamp,
    *,
    funding_days: int = 7,
    liquidity_days: int = 14,
    min_median_spot_volume: float = 100_000.0,
    min_funding_events: int = 5,
    financing_annual_rate: float = 0.035,
    roundtrip_cost_bps: float = 28.0,
    horizon_days: int = 90,
    safety_margin_annual: float = 0.01,
    max_positions: int = 8,
    max_weight: float = 0.25,
    excluded_symbols: set[str] | None = None,
) -> tuple[dict[str, float], list[dict], dict]:
    """Select only positive expected-net-carry names; unfunded capital stays in cash."""
    excluded = set(LEVERAGED_OR_INVERSE_SYMBOLS if excluded_symbols is None else excluded_symbols)
    cost_annual = float(roundtrip_cost_bps) / 10_000.0 * 365.0 / float(horizon_days)
    required_annual = float(financing_annual_rate) + cost_annual + float(safety_margin_annual)
    rows = []
    diagnostics = []
    for base, panel in panels.items():
        if base in excluded:
            continue
        funding, events = trailing_funding_annualized(panel, data_end, funding_days)
        volume = robust_median_spot_volume(root, base, data_end, liquidity_days)
        expected_net = funding - required_annual if np.isfinite(funding) else float("nan")
        row = {
            "symbol": base,
            "trailing_funding_annual": funding,
            "median_spot_quote_volume_usd_per_hour": volume,
            "funding_events": events,
            "expected_net_carry_annual_before_price_risk": expected_net,
            "excluded_leveraged_or_inverse": False,
        }
        eligible = (
            np.isfinite(funding) and np.isfinite(volume)
            and volume >= float(min_median_spot_volume)
            and events >= int(min_funding_events)
            and expected_net > 0.0
        )
        row["eligible"] = bool(eligible)
        diagnostics.append(row)
        if eligible:
            rows.append(row)
    rows.sort(key=lambda x: x["trailing_funding_annual"], reverse=True)
    selected = rows[: int(max_positions)]
    if not selected:
        weights = {}
    else:
        weight = min(float(max_weight), 1.0 / len(selected))
        weights = {row["symbol"]: weight for row in selected}
    meta = {
        "funding_days": int(funding_days),
        "liquidity_days": int(liquidity_days),
        "min_median_spot_volume_usd_per_hour": float(min_median_spot_volume),
        "min_funding_events": int(min_funding_events),
        "financing_annual_rate": float(financing_annual_rate),
        "roundtrip_cost_bps": float(roundtrip_cost_bps),
        "horizon_days": int(horizon_days),
        "cost_annualized_at_horizon": cost_annual,
        "safety_margin_annual": float(safety_margin_annual),
        "required_trailing_funding_annual": required_annual,
        "max_positions": int(max_positions),
        "max_weight": float(max_weight),
        "cash_weight": float(max(0.0, 1.0 - sum(weights.values()))),
        "excluded_leveraged_or_inverse_symbols": sorted(excluded),
    }
    meta["diagnostics"] = sorted(diagnostics, key=lambda x: x["trailing_funding_annual"] if np.isfinite(x["trailing_funding_annual"]) else -999.0, reverse=True)
    return weights, selected, meta


def load_panels(root: Path, symbols: list[str], end: pd.Timestamp, lookback_days: int = 21) -> dict[str, pd.DataFrame]:
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    start = end - pd.Timedelta(days=lookback_days)
    panels = {}
    for base in symbols:
        try:
            panel, _ = load_pair(root, base, split_events)
            panel = panel[(panel.index >= start) & (panel.index < end)]
            if len(panel):
                panels[base] = panel
        except Exception:
            continue
    return panels


def as_naive_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def next_decision_boundary(now: pd.Timestamp | None = None, minimum_lead_minutes: int = 30) -> pd.Timestamp:
    now = pd.Timestamp.utcnow().tz_localize(None) if now is None else as_naive_utc(now)
    boundary = now.floor("h") + pd.Timedelta(hours=1)
    if boundary - now < pd.Timedelta(minutes=minimum_lead_minutes):
        boundary += pd.Timedelta(hours=1)
    return boundary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--decisions", default="artifacts/binance_samevenue_forward/decisions.jsonl")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--boundary", default=None)
    ap.add_argument("--data-end", default=None, help="exclusive selection-data end; default UTC midnight before creation day")
    args = ap.parse_args()
    root = Path(args.artifact_root)
    created = pd.Timestamp.utcnow().tz_localize(None)
    boundary = as_naive_utc(args.boundary) if args.boundary else next_decision_boundary(created)
    data_end = as_naive_utc(args.data_end) if args.data_end else created.normalize()
    if boundary <= created:
        raise ValueError("decision boundary must be in the future")
    if data_end >= boundary:
        raise ValueError("selection data end must be before the decision boundary")
    symbols = json.loads(Path(args.universe).read_text())["overlap_symbols"]
    panels = load_panels(root, symbols, data_end)
    weights, selected, meta = select_financing_gated_carry(panels, root, data_end)
    record = {
        "decision_boundary": boundary.isoformat(),
        "created_utc": created.replace(tzinfo=timezone.utc).isoformat(),
        "experiment": "binance_samevenue_robustliquidity_financing_gated_static_carry_forward",
        "research_only": True,
        "live_trading_authorized": False,
        "selection_data_window": {
            "funding_start": (data_end - pd.Timedelta(days=meta["funding_days"])).isoformat(),
            "liquidity_start": (data_end - pd.Timedelta(days=meta["liquidity_days"])).isoformat(),
            "end": data_end.isoformat(),
        },
        "causal_note": "selection uses only public/archive rows ending before the immutable decision boundary; unallocated weight is cash rather than forced diversification",
        "corporate_action_note": "leveraged/inverse ETF-like tickers are excluded, but ordinary equity corporate actions, trading pauses, liquidation, rounding, exact depth, and margin risk remain unresolved",
        "portfolios": {
            "robust_median_financing_gated_static": {
                "weights": weights,
                "selection": selected,
                "gate": meta,
            }
        },
    }
    path = Path(args.decisions)
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                prior = json.loads(line)
            except json.JSONDecodeError:
                continue
            if prior.get("decision_boundary") == record["decision_boundary"] and prior.get("experiment") == record["experiment"]:
                raise ValueError("immutable decision already exists for " + record["decision_boundary"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(json.dumps({"boundary": record["decision_boundary"], "weights": weights, "cash_weight": meta["cash_weight"], "selected": [x["symbol"] for x in selected]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
