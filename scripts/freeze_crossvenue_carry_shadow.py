"""Freeze an immutable research-only OKX/Hyperliquid cross-venue carry shadow."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scripts.analyze_crossvenue_forward_snapshots import analyze_crossvenue_snapshots
from scripts.validate_binance_samevenue_carry import LEVERAGED_OR_INVERSE_SYMBOLS

EXCLUDED_SYMBOLS = set(LEVERAGED_OR_INVERSE_SYMBOLS) | {"SNDK"}


def as_naive_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def next_boundary(created: pd.Timestamp, hours: int = 4) -> pd.Timestamp:
    created = as_naive_utc(created)
    boundary = created.normalize()
    while boundary <= created:
        boundary += pd.Timedelta(hours=int(hours))
    return boundary


def load_existing_boundaries(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("decision_boundary"):
                out.add(str(row["decision_boundary"]))
    return out


def select_crossvenue_shadow(
    analysis: dict,
    *,
    min_abs_mean_spread_annual: float = 0.04,
    min_sign_same_fraction: float = 0.90,
    max_visible_breakeven_days: float = 5.0,
    max_positions: int = 3,
    max_weight: float = 0.25,
) -> tuple[dict[str, dict], list[dict], dict]:
    eligible_rows = []
    diagnostics = []
    for row in analysis.get("symbols", []):
        symbol = str(row.get("symbol", "")).replace("USDT", "")
        mean_spread = row.get("mean_spread_ann")
        sign_same = row.get("sign_same_fraction")
        breakeven = row.get("breakeven_days_latest_cost")
        visible_complete = bool(row.get("visible_book_complete"))
        reasons = []
        if symbol in EXCLUDED_SYMBOLS:
            reasons.append("excluded leveraged/inverse or corporate-action-rebased symbol")
        if not visible_complete:
            reasons.append("incomplete visible book")
        if not bool(row.get("fresh_spread")):
            reasons.append("stale funding spread")
        if row.get("okx_cross_tier_error"):
            reasons.append("OKX margin tier unsupported")
        if mean_spread is None or abs(float(mean_spread)) < float(min_abs_mean_spread_annual):
            reasons.append("mean funding spread below threshold")
        elif row.get("latest_spread_ann") is not None and float(mean_spread) * float(row["latest_spread_ann"]) <= 0.0:
            reasons.append("mean and latest funding spread signs disagree")
        if sign_same is None or float(sign_same) < float(min_sign_same_fraction):
            reasons.append("funding spread sign unstable")
        if breakeven is None or float(breakeven) > float(max_visible_breakeven_days):
            reasons.append("visible-book breakeven too slow or unavailable")
        diagnostic = {
            "symbol": symbol,
            "direction": row.get("direction"),
            "mean_spread_ann": mean_spread,
            "latest_spread_ann": row.get("latest_spread_ann"),
            "sign_same_fraction": sign_same,
            "visible_roundtrip_cost_bps": row.get("selected_roundtrip_cost_bps"),
            "visible_breakeven_days": breakeven,
            "convergence_breakeven_days": row.get("convergence_breakeven_days_latest_cost"),
            "latest_basis_bps": row.get("latest_basis_bps"),
            "basis_std_bps": row.get("basis_std_bps"),
            "eligible": not reasons,
            "exclusion_reasons": reasons,
        }
        diagnostics.append(diagnostic)
        if not reasons:
            eligible_rows.append(diagnostic)
    eligible_rows.sort(key=lambda row: (float(row["visible_breakeven_days"]), -abs(float(row["mean_spread_ann"]))))
    selected_rows = eligible_rows[: int(max_positions)]
    weight = min(float(max_weight), 1.0 / len(selected_rows)) if selected_rows else 0.0
    positions = {
        row["symbol"]: {
            "weight": weight,
            "direction": row["direction"],
            "entry_reason": "stable cross-venue funding spread with complete visible-book cost below the ex ante breakeven gate",
        }
        for row in selected_rows
    }
    meta = {
        "min_abs_mean_spread_annual": float(min_abs_mean_spread_annual),
        "min_sign_same_fraction": float(min_sign_same_fraction),
        "max_visible_breakeven_days": float(max_visible_breakeven_days),
        "max_positions": int(max_positions),
        "max_weight": float(max_weight),
        "cash_weight": float(1.0 - weight * len(selected_rows)),
        "excluded_symbols": sorted(EXCLUDED_SYMBOLS),
        "diagnostics": diagnostics,
    }
    return positions, selected_rows, meta


def freeze_decision(
    snapshot_path: Path,
    decisions_path: Path,
    *,
    boundary: pd.Timestamp,
    created: pd.Timestamp,
    max_positions: int = 3,
) -> dict:
    boundary = as_naive_utc(boundary)
    created = as_naive_utc(created)
    if boundary <= created:
        raise ValueError("decision boundary must be in the future")
    boundary_key = boundary.isoformat()
    if boundary_key in load_existing_boundaries(decisions_path):
        raise ValueError(f"immutable decision already exists for {boundary_key}")
    analysis = analyze_crossvenue_snapshots(snapshot_path, asof=created)
    positions, selected, meta = select_crossvenue_shadow(analysis, max_positions=max_positions)
    record = {
        "decision_boundary": boundary_key,
        "created_utc": created.replace(tzinfo=timezone.utc).isoformat(),
        "experiment": "okx_hyperliquid_crossvenue_structural_funding_carry_shadow",
        "research_only": True,
        "live_trading_authorized": False,
        "input_snapshot_rows": analysis.get("rows"),
        "selection_data_window": {"start_utc": analysis.get("start_utc"), "end_utc": analysis.get("end_utc")},
        "positions": positions,
        "cash_weight": meta["cash_weight"],
        "selection_meta": meta,
        "causal_note": "selection uses only forward recorder snapshots strictly before the immutable decision boundary; unallocated weight is cash",
        "cost_note": "visible-book and convergence-stress costs are diagnostics, not a transfer/liquidation/corporate-action model",
    }
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    with open(decisions_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", type=Path, default=Path("artifacts/crossvenue_perp_metrics_5m.jsonl"))
    parser.add_argument("--decisions", type=Path, default=Path("artifacts/crossvenue_carry_forward/decisions.jsonl"))
    parser.add_argument("--boundary", default=None)
    parser.add_argument("--max-positions", type=int, default=3)
    args = parser.parse_args()
    created = as_naive_utc(pd.Timestamp.utcnow())
    boundary = as_naive_utc(args.boundary) if args.boundary else next_boundary(created)
    record = freeze_decision(
        args.snapshots,
        args.decisions,
        boundary=pd.Timestamp(boundary),
        created=created,
        max_positions=args.max_positions,
    )
    print(json.dumps(record, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
