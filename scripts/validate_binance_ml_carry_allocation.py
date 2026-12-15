"""Economic walk-forward validation of ML-selected Binance same-venue funding carry."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.freeze_binance_samevenue_shadow import robust_median_spot_volume
from scripts.validate_binance_dynamic_allocation import (
    evaluate_allocation,
    load_full_history_panels,
)
from scripts.validate_binance_funding_forecast import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    build_weekly_funding_features,
    json_safe,
    monthly_premium_frame,
    spot_volume_frame,
)
from scripts.validate_binance_samevenue_carry import (
    LEVERAGED_OR_INVERSE_SYMBOLS,
    load_dividend_events,
    merge_dividend_event_maps,
)


def fit_ridge(train: pd.DataFrame, feature_columns: list[str]):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    coverage = train["target_coverage"] if "target_coverage" in train else pd.Series(1.0, index=train.index)
    train = train.loc[coverage >= 0.60]
    fit = train.dropna(subset=list(feature_columns) + ["target"]).copy()
    if not len(fit):
        return None, 0
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3.0, 3.0, 13)))
    model.fit(fit[list(feature_columns)], fit["target"])
    return model, len(fit)


def build_ml_allocation_schedule(
    features: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    root: Path,
    *,
    feature_columns: list[str],
    top_n: int = 8,
    buffer: int = 4,
    min_train_weeks: int = 6,
    min_median_spot_volume: float = 100_000.0,
    financing_annual_rate: float = 0.035,
    safety_margin_annual: float = 0.01,
    require_positive_net: bool = False,
    hysteresis: bool = False,
    entry_threshold_annual: float | None = None,
    exit_threshold_annual: float | None = None,
) -> tuple[dict[str, pd.Series], list[dict]]:
    """Create causal equal-weight allocations from expanding weekly funding forecasts."""
    boundaries = sorted(pd.Timestamp(x) for x in features["boundary"].unique())
    desired = {base: pd.Series(0.0, index=panel.index) for base, panel in panels.items()}
    current: list[str] = []
    rows = []
    for boundary in boundaries:
        train = features[(features["boundary"] < boundary) & features["target"].notna()]
        test = features[features["boundary"] == boundary].copy()
        if train["boundary"].nunique() < int(min_train_weeks) or not len(test):
            continue
        model, train_rows = fit_ridge(train, list(feature_columns))
        if model is None:
            continue
        test["score"] = model.predict(test[list(feature_columns)])
        liquidity = {base: robust_median_spot_volume(root, base, boundary) for base in test["symbol"]}
        test["median_spot_volume"] = test["symbol"].map(liquidity)
        eligible = test[
            (~test["symbol"].isin(LEVERAGED_OR_INVERSE_SYMBOLS))
            & (test["median_spot_volume"] >= float(min_median_spot_volume))
            & np.isfinite(test["score"])
        ].sort_values("score", ascending=False)
        required = float(financing_annual_rate) + float(safety_margin_annual)
        if require_positive_net:
            eligible = eligible[eligible["score"] > required]
        score_by_base = dict(zip(eligible["symbol"], eligible["score"]))
        if hysteresis and entry_threshold_annual is None:
            cost_annual = 28.0 / 10_000.0 * 365.0 / 90.0
            entry_threshold_annual = float(financing_annual_rate) + cost_annual + float(safety_margin_annual)
        if hysteresis and exit_threshold_annual is None:
            exit_threshold_annual = float(financing_annual_rate)
        if entry_threshold_annual is not None:
            candidates = list(eligible[eligible["score"] > float(entry_threshold_annual)]["symbol"])
        else:
            candidates = list(eligible["symbol"])
        if hysteresis and current:
            # Enter only above the higher entry threshold, but do not churn out
            # merely because rank ordering moved. Exit when expected carry falls
            # below the lower economic floor or the instrument becomes ineligible.
            if exit_threshold_annual is None:
                keep = [base for base in current if base in candidates[: top_n + buffer]]
            else:
                keep = [
                    base for base in current
                    if base in score_by_base and float(score_by_base[base]) > float(exit_threshold_annual)
                ]
            additions = [base for base in candidates if base not in keep][: max(0, top_n - len(keep))]
            selected = (keep + additions)[:top_n]
        elif buffer and current:
            keep = [base for base in current if base in candidates[: top_n + buffer]]
            additions = [base for base in candidates if base not in keep][: max(0, top_n - len(keep))]
            selected = (keep + additions)[:top_n]
        else:
            selected = candidates[:top_n]
        turnover = (len(set(current) - set(selected)) + len(set(selected) - set(current))) / max(float(top_n), 1.0)
        rows.append({
            "boundary": boundary.isoformat(),
            "selected": selected,
            "scores": {str(r["symbol"]): float(r["score"]) for _, r in eligible.head(top_n + buffer).iterrows()},
            "selected_median_spot_volumes": {base: float(liquidity.get(base, np.nan)) for base in selected},
            "train_rows": int(train_rows),
            "replacement_turnover_fraction": float(turnover),
        })
        current = selected
        for base, series in desired.items():
            loc = int(series.index.searchsorted(boundary, side="right"))
            if loc < len(series):
                series.iloc[loc:] = 1.0 / float(top_n) if base in selected else 0.0
    for series in desired.values():
        if len(series):
            series.iloc[-1] = 0.0
    return desired, rows


def allocation_boundaries(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Weekly decision boundaries; the final boundary may have a missing future label.

    Missing outcomes are valid in test rows and are not used for prediction, so
    truncating the grid merely to complete a label would skip a real rebalance.
    """
    return list(pd.date_range(start, end - pd.Timedelta(days=1), freq="7D"))


def run_validation(root: Path, universe_path: Path, start: pd.Timestamp, end: pd.Timestamp, data_start: pd.Timestamp, min_median_spot_volume: float = 100_000.0) -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    panels = load_full_history_panels(root, symbols, data_start, end)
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
    boundaries = allocation_boundaries(start, end)
    features = build_weekly_funding_features(panels, volume_frames, boundaries, premium_frames, include_target=True)
    dividend_events = merge_dividend_event_maps(
        load_dividend_events(root / "binance_equity_dividend_events_expanded.jsonl"),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    scenarios = {}
    schedules = {}
    configs = [
        ("ml_mechanism_weekly_top8", FEATURE_COLUMNS, False),
        ("ml_mechanism_weekly_gated_top8", FEATURE_COLUMNS, True),
        ("ml_base_weekly_top8", BASE_FEATURE_COLUMNS, False),
        ("ml_mechanism_hysteresis_top8", FEATURE_COLUMNS, "hysteresis"),
        ("ml_base_hysteresis_top8", BASE_FEATURE_COLUMNS, "hysteresis"),
    ]
    for name, columns, gated in configs:
        desired, rows = build_ml_allocation_schedule(
            features, panels, root,
            feature_columns=list(columns), top_n=8, buffer=4,
            min_median_spot_volume=float(min_median_spot_volume),
            require_positive_net=gated is True,
            hysteresis=gated == "hysteresis",
        )
        scenario_start = pd.Timestamp(rows[0]["boundary"]) if rows else start
        scenarios[name] = evaluate_allocation(panels, desired, dividend_events, evaluation_start=scenario_start)
        min_volumes = []
        for row in rows:
            vals = [v for v in row.get("selected_median_spot_volumes", {}).values() if np.isfinite(v)]
            if vals:
                min_volumes.append(min(vals))
        entry_hours = [(100000.0 / 8.0) / (0.01 * v) for v in min_volumes]
        schedules[name] = {
            "rows": rows,
            "mean_replacement_turnover_fraction": float(np.mean([x["replacement_turnover_fraction"] for x in rows])) if rows else 0.0,
            # At 1% participation of median hourly spot volume, hours needed to
            # enter one equal-weight leg of a $100k portfolio in the thinnest name.
            "mean_estimated_worst_entry_hours_100k_at_1pct_participation": float(np.mean(entry_hours)) if entry_hours else None,
            "max_estimated_worst_entry_hours_100k_at_1pct_participation": float(np.max(entry_hours)) if entry_hours else None,
            "mean_minimum_selected_median_spot_volume": float(np.mean(min_volumes)) if min_volumes else None,
        }
    return json_safe({
        "caveat": "small 15-week expanding evaluation; exact fixed-quantity funding/price/cost/financing replay but no order-book depth, liquidation, margin distress, corporate-action pause, or production latency model",
        "start": str(start), "end": str(end), "data_start": str(data_start),
        "feature_rows": int(len(features)), "min_median_spot_volume": float(min_median_spot_volume), "scenarios": scenarios, "schedules": schedules,
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--data-start", default="2026-06-01")
    ap.add_argument("--min-median-spot-volume", type=float, default=100_000.0)
    ap.add_argument("--out", default="artifacts/research_loop/binance_ml_carry_allocation_validation.json")
    args = ap.parse_args()
    result = run_validation(
        Path(args.artifact_root), Path(args.universe), pd.Timestamp(args.start), pd.Timestamp(args.end), pd.Timestamp(args.data_start), args.min_median_spot_volume
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        name: {
            "total_pct": round(v["total_return"] * 100, 3),
            "ann_pct": round(v["annualized_simple_return"] * 100, 2),
            "sharpe": round(v["sharpe"], 2),
            "funding_pct": round(v["funding_pnl"] * 100, 3),
            "price_pct": round(v["price_pnl"] * 100, 3),
            "cost_pct": round(v["cost_pnl"] * 100, 3),
        }
        for name, v in result["scenarios"].items() if v
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
