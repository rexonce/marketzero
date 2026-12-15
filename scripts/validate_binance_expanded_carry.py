"""Validate Binance bStock/perp carry across the full discovered pair universe."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_samevenue_carry import (
    evaluate_static_carry,
    load_dividend_events,
    load_pair,
    load_split_events,
    merge_dividend_event_maps,
    select_by_training_funding,
)

def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


ORIGINAL16 = {
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA", "QQQ",
}


def full_history_cohort(panels: dict[str, pd.DataFrame], required_start: pd.Timestamp,
                        min_rows: int, required_end: pd.Timestamp | None = None) -> list[str]:
    out = []
    for base, panel in panels.items():
        window = panel
        if required_end is not None:
            window = window[(window.index >= required_start) & (window.index < required_end)]
        if len(window) >= int(min_rows) and panel.index.min() <= required_start:
            out.append(base)
    return sorted(out)


def funding_persistence_summary(panels: dict[str, pd.DataFrame], train_end: pd.Timestamp,
                                start: pd.Timestamp, end: pd.Timestamp) -> dict:
    rows = []
    for base, panel in panels.items():
        train = panel[panel.index < train_end]["fund"].mean()
        holdout = panel[(panel.index >= start) & (panel.index < end)]["fund"].mean()
        if np.isfinite(train) and np.isfinite(holdout):
            rows.append({"symbol": base, "train": float(train), "holdout": float(holdout)})
    df = pd.DataFrame(rows)
    if not len(df):
        return {}
    out = {
        "symbols": int(len(df)),
        "pearson": finite_or_none(df["train"].corr(df["holdout"])),
        "spearman": finite_or_none(df["train"].rank().corr(df["holdout"].rank())),
        "holdout_positive_fraction": float((df["holdout"] > 0.0).mean()),
        "holdout_mean_bp_per_hour": float(df["holdout"].mean() * 1e4),
    }
    for n in [8, 16, 24]:
        top = df.nlargest(min(n, len(df)), "train")
        rest = df.drop(top.index)
        out[f"top{n}"] = {
            "train_mean_bp_per_hour": float(top["train"].mean() * 1e4),
            "holdout_mean_bp_per_hour": float(top["holdout"].mean() * 1e4),
            "rest_holdout_mean_bp_per_hour": float(rest["holdout"].mean() * 1e4) if len(rest) else None,
            "holdout_positive_fraction": float((top["holdout"] > 0.0).mean()),
        }
    return out


def training_spot_volume_usd(root: Path, symbols: list[str], train_end: pd.Timestamp) -> dict[str, float]:
    out = {}
    for base in symbols:
        path = root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv"
        try:
            df = pd.read_csv(path, usecols=["open_time", "quote_volume"])
            df["date"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit="ms")
            train = df[df["date"] < train_end]
            if len(train):
                out[base] = float(pd.to_numeric(train["quote_volume"], errors="coerce").mean())
        except Exception:
            continue
    return out


def run_validation(root: Path, universe_path: Path, dividend_path: Path) -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    panels = {}
    errors = {}
    for base in symbols:
        try:
            panel, _ = load_pair(root, base, split_events)
            if len(panel):
                panels[base] = panel
        except Exception as exc:  # noqa: BLE001 - incomplete listings stay out of the full-history cohort
            errors[base] = str(exc)[:200]
    if not panels:
        raise RuntimeError("no expanded Binance carry panels")

    train_end = pd.Timestamp("2026-10-16")
    start = pd.Timestamp("2026-10-16")
    end = pd.Timestamp("2026-12-01")
    required_start = pd.Timestamp("2026-10-01")
    # 2026-10-01 through 2026-11-30 inclusive is 1,464 hourly rows. Requiring
    # 1,400 allows small exchange gaps but excludes late listings.
    cohort = full_history_cohort(panels, required_start, 1400, end)
    cohort_panels = {base: panels[base] for base in cohort}

    def scenario_common(selected_symbols: list[str]) -> pd.DatetimeIndex:
        common = None
        for base in selected_symbols:
            panel = cohort_panels[base]
            common = panel.index if common is None else common.intersection(panel.index)
        return common.sort_values() if common is not None else pd.DatetimeIndex([])

    dividend_events = merge_dividend_event_maps(
        load_dividend_events(dividend_path),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    kwargs = {"dividend_events": dividend_events, "split_events": split_events}

    selected, ranking = select_by_training_funding(cohort_panels, train_end, 24)
    original_selected, _ = select_by_training_funding(
        {b: p for b, p in cohort_panels.items() if b in ORIGINAL16}, train_end, 8
    )
    scenarios = {}
    for top_n in [8, 16, 24]:
        scenarios[f"expanded_top{top_n}"] = evaluate_static_carry(
            cohort_panels, scenario_common(selected[:top_n]), selected[:top_n], start, end, 28.0, **kwargs
        )
    scenarios["original16_universe_top8"] = evaluate_static_carry(
        cohort_panels, scenario_common(original_selected), original_selected, start, end, 28.0, **kwargs
    )
    scenarios["expanded_all_cohort_equalweight"] = evaluate_static_carry(
        cohort_panels, scenario_common(cohort), cohort, start, end, 28.0, **kwargs
    )
    spot_volume = training_spot_volume_usd(root, cohort, train_end)
    liquidity_selected = {}
    for threshold in [50_000.0, 100_000.0, 500_000.0]:
        liquid = {base for base, value in spot_volume.items() if value >= threshold}
        liquid_ranked = [base for _, base in ranking if base in liquid]
        liquidity_selected[str(int(threshold))] = liquid_ranked[:24]
        scenarios[f"expanded_liquid{int(threshold / 1000)}k_top24"] = evaluate_static_carry(
            cohort_panels, scenario_common(liquid_ranked[:24]), liquid_ranked[:24], start, end, 28.0, **kwargs
        )
    positive_train = [base for value, base in ranking if value > 0.0 and base in cohort][:24]
    scenarios["positive_train_top24_sanity"] = evaluate_static_carry(
        cohort_panels, scenario_common(positive_train), positive_train, start, end, 28.0, **kwargs
    )
    for scenario in scenarios.values():
        if scenario:
            scenario["capital_adjusted_spot_plus_50pct_margin"] = {
                "total_return_on_capital": scenario["total_return"] / 1.5,
                "annualized_simple_return_on_capital": scenario["annualized_simple_return"] / 1.5,
            }
    return {
        "caveat": "full-history cohort excludes late listings and dead/removed pairs; ticker overlap does not prove identical economic reference; dividends outside Yahoo coverage, product-specific leveraged/inverse ETF treatment, halts, collateral liquidation, liquidity, and exact margin rules remain unresolved",
        "universe_count": len(symbols),
        "loaded_pair_count": len(panels),
        "full_history_cohort_count": len(cohort),
        "full_history_cohort": cohort,
        "training_ranking_top24": ranking[:24],
        "selected_top24": selected,
        "original16_selected": original_selected,
        "dividend_event_symbol_count": len(dividend_events),
        "funding_persistence": funding_persistence_summary(cohort_panels, train_end, start, end),
        "training_spot_volume_usd": spot_volume,
        "liquidity_selected": liquidity_selected,
        "errors": errors,
        "scenarios": scenarios,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--dividends", default="artifacts/binance_equity_dividend_events_expanded.jsonl")
    ap.add_argument("--out", default="artifacts/research_loop/binance_expanded_carry_validation.json")
    args = ap.parse_args()
    result = run_validation(Path(args.artifact_root), Path(args.universe), Path(args.dividends))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    printable = {
        k: {
            "total_pct": round(v["total_return"] * 100, 3),
            "ann_pct": round(v["annualized_simple_return"] * 100, 2),
            "sharpe": round(v["sharpe"], 2),
            "funding_pct": round(v["mean_funding_pnl"] * 100, 3),
            "price_pct": round(v["mean_price_pnl"] * 100, 3),
        }
        for k, v in result["scenarios"].items() if v
    }
    print(json.dumps({"cohort": result["full_history_cohort_count"], "scenarios": printable}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
