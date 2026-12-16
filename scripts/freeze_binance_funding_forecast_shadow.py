"""Freeze a research-only carry shadow selected by the causal funding-forecast model."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.freeze_binance_samevenue_shadow import (
    as_naive_utc,
    next_decision_boundary,
    robust_median_spot_volume,
)
from scripts.validate_binance_funding_forecast import (
    FEATURE_COLUMNS,
    build_weekly_funding_features,
    load_panels,
    monthly_premium_frame,
    spot_volume_frame,
)
from scripts.validate_binance_samevenue_carry import LEVERAGED_OR_INVERSE_SYMBOLS
from scripts.binance_live_basis_gate import evaluate_basis_gate, load_live_basis_quotes



def utc_epoch_ms(ts: pd.Timestamp) -> int:
    return int((as_naive_utc(ts) - pd.Timestamp("1970-01-01")).total_seconds() * 1000)


def require_before_boundary(timestamp_ms: int, boundary: pd.Timestamp, label: str) -> None:
    if int(timestamp_ms) >= utc_epoch_ms(boundary):
        raise ValueError(f"{label} is not causally before decision boundary {boundary.isoformat()}")


def train_funding_forecast_model(features: pd.DataFrame):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    coverage = features["target_coverage"] if "target_coverage" in features else pd.Series(1.0, index=features.index)
    train = features.loc[coverage >= 0.60].dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3.0, 3.0, 13)))
    model.fit(train[FEATURE_COLUMNS], train["target"])
    return model, train


def build_forecast_features(root: Path, symbols: list[str], data_end: pd.Timestamp, train_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    panels = load_panels(root, symbols, pd.Timestamp("2026-06-01"), data_end)
    volume_frames = {}
    premium_frames = {}
    for base in panels:
        try:
            volume_frames[base] = spot_volume_frame(root, base)
        except Exception:
            pass
        try:
            premium_frames[base] = monthly_premium_frame(root, base)
        except Exception:
            pass
    train_boundaries = list(pd.date_range(pd.Timestamp("2026-07-01"), train_end - pd.Timedelta(days=8), freq="7D"))
    train_features = build_weekly_funding_features(panels, volume_frames, train_boundaries, premium_frames, include_target=True)
    current = build_weekly_funding_features(panels, volume_frames, [data_end], premium_frames, include_target=False)
    return train_features, current, panels


def select_forecast_gated_carry(
    train_features: pd.DataFrame,
    current_features: pd.DataFrame,
    root: Path,
    data_end: pd.Timestamp,
    *,
    min_median_spot_volume: float = 100_000.0,
    financing_annual_rate: float = 0.035,
    roundtrip_cost_bps: float = 28.0,
    horizon_days: int = 90,
    safety_margin_annual: float = 0.01,
    max_positions: int = 8,
    max_weight: float = 0.25,
    liquidity_days: int = 14,
) -> tuple[dict[str, float], list[dict], dict]:
    model, train = train_funding_forecast_model(train_features)
    current = current_features.dropna(subset=FEATURE_COLUMNS).copy()
    if len(current):
        current["predicted_funding_annual"] = model.predict(current[FEATURE_COLUMNS])
    else:
        current["predicted_funding_annual"] = []
    cost_annual = float(roundtrip_cost_bps) / 10_000.0 * 365.0 / float(horizon_days)
    required_annual = float(financing_annual_rate) + cost_annual + float(safety_margin_annual)
    rows = []
    diagnostics = []
    for row in current.to_dict("records"):
        base = str(row["symbol"])
        volume = robust_median_spot_volume(root, base, data_end, liquidity_days)
        predicted = float(row["predicted_funding_annual"])
        expected_net = predicted - required_annual
        out = {
            "symbol": base,
            "predicted_funding_annual": predicted,
            "trailing_funding_annual": float(row["fund7"]),
            "median_spot_quote_volume_usd_per_hour": volume,
            "expected_net_carry_annual_before_price_risk": expected_net,
            "excluded_leveraged_or_inverse": base in LEVERAGED_OR_INVERSE_SYMBOLS,
        }
        eligible = (
            base not in LEVERAGED_OR_INVERSE_SYMBOLS
            and np.isfinite(predicted) and np.isfinite(volume)
            and volume >= float(min_median_spot_volume)
            and expected_net > 0.0
        )
        out["eligible"] = bool(eligible)
        diagnostics.append(out)
        if eligible:
            rows.append(out)
    rows.sort(key=lambda x: x["predicted_funding_annual"], reverse=True)
    selected = rows[: int(max_positions)]
    weight = min(float(max_weight), 1.0 / len(selected)) if selected else 0.0
    weights = {row["symbol"]: weight for row in selected}
    meta = {
        "train_rows": int(len(train)),
        "train_weeks": int(train["boundary"].nunique()) if len(train) else 0,
        "feature_columns": FEATURE_COLUMNS,
        "funding_days": 7,
        "liquidity_days": int(liquidity_days),
        "min_median_spot_volume_usd_per_hour": float(min_median_spot_volume),
        "financing_annual_rate": float(financing_annual_rate),
        "roundtrip_cost_bps": float(roundtrip_cost_bps),
        "horizon_days": int(horizon_days),
        "cost_annualized_at_horizon": cost_annual,
        "safety_margin_annual": float(safety_margin_annual),
        "required_predicted_funding_annual": required_annual,
        "max_positions": int(max_positions),
        "max_weight": float(max_weight),
        "cash_weight": float(max(0.0, 1.0 - sum(weights.values()))),
        "excluded": sorted(LEVERAGED_OR_INVERSE_SYMBOLS),
        "diagnostics": diagnostics,
    }
    return weights, selected, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--decisions", default="artifacts/binance_samevenue_forward/decisions.jsonl")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--boundary", default=None)
    ap.add_argument("--data-end", default=None)
    ap.add_argument("--train-end", default="2026-12-01")
    args = ap.parse_args()
    root = Path(args.artifact_root)
    created = pd.Timestamp.utcnow().tz_localize(None)
    boundary = as_naive_utc(args.boundary) if args.boundary else next_decision_boundary(created)
    data_end = as_naive_utc(args.data_end) if args.data_end else created.normalize() - pd.Timedelta(days=1)
    train_end = as_naive_utc(args.train_end)
    if boundary <= created:
        raise ValueError("decision boundary must be in the future")
    if data_end >= boundary:
        raise ValueError("selection data end must be before the decision boundary")
    symbols = json.loads(Path(args.universe).read_text())["overlap_symbols"]
    train_features, current_features, _ = build_forecast_features(root, symbols, data_end, train_end)
    weights, selected, meta = select_forecast_gated_carry(train_features, current_features, root, data_end)
    basis_gate = {"enabled": True, "symbols": {}, "error": "no funding-selected candidates"}
    basis_weights = {}
    basis_selected = []
    if selected:
        candidate_symbols = [str(row["symbol"]) for row in selected]
        try:
            asof_ms = int(time.time() * 1000)
            require_before_boundary(asof_ms, boundary, "live basis signal timestamp")
            live_quotes = load_live_basis_quotes(root, candidate_symbols, asof_ms, 3_600_000)
            basis_gate = evaluate_basis_gate(live_quotes, candidate_symbols, asof_ms)
            passed = {symbol for symbol, row in (basis_gate.get("symbols") or {}).items() if row.get("pass")}
            basis_weights = {symbol: weight for symbol, weight in weights.items() if symbol in passed}
            basis_selected = [row for row in selected if str(row["symbol"]) in passed]
        except Exception as exc:  # noqa: BLE001 - optional gate must fail closed, not block the funding-only freeze
            basis_gate = {"enabled": True, "symbols": {}, "error": str(exc)[:300]}
            basis_weights = {}
            basis_selected = []
    basis_meta = {
        "cash_weight": float(max(0.0, 1.0 - sum(basis_weights.values()))),
        "basis_gate": basis_gate,
        "comparison_note": "uses the same per-name weights as the funding-only portfolio; excluded weight remains cash so the incremental effect is entry selection rather than leverage scaling",
    }
    record = {
        "decision_boundary": boundary.isoformat(),
        "created_utc": created.replace(tzinfo=timezone.utc).isoformat(),
        "experiment": "binance_samevenue_funding_forecast_financing_gated_static_carry_forward",
        "research_only": True,
        "live_trading_authorized": False,
        "selection_data_window": {
            "feature_end": data_end.isoformat(),
            "train_end": train_end.isoformat(),
        },
        "causal_note": "weekly ridge forecasts are trained only on completed pre-December targets; default features end at the last fully completed daily archive boundary (conservatively lagged one day because Binance publication is delayed), and unallocated weight is cash",
        "structural_break_note": "Binance off-hours funding-coefficient rules changed in December, so this is a distribution-shift stress test rather than a validated production model",
        "corporate_action_note": "leveraged/inverse ETF-like tickers are excluded, but ordinary equity corporate actions, trading pauses, liquidation, rounding, exact depth, and margin risk remain unresolved",
        "live_basis_note": "the parallel basis-gated portfolio uses synchronized receive-time top-of-book evidence captured before freeze; it is a fixed entry-timing rule and missing live evidence fails closed",
        "portfolios": {
            "funding_forecast_financing_gated_static": {
                "weights": weights,
                "selection": selected,
                "gate": meta,
            },
            "funding_forecast_basis_gated_static": {
                "weights": basis_weights,
                "selection": basis_selected,
                "gate": basis_meta,
            },
        },
    }
    require_before_boundary(int(time.time() * 1000), boundary, "immutable decision write time")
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
    print(json.dumps({
        "boundary": record["decision_boundary"],
        "weights": weights,
        "cash_weight": meta["cash_weight"],
        "selected": [x["symbol"] for x in selected],
        "basis_gated_weights": basis_weights,
        "basis_gated_selected": [x["symbol"] for x in basis_selected],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
