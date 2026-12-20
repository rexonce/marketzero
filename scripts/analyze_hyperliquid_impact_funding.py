"""Validate Hyperliquid xyz impact-premium funding reconstruction.

The forward tape already contains the venue's exact impact prices once per
minute.  This analyzer tests whether the documented formula predicts realized
hourly funding better than simple settlement persistence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

ZERO_INTEREST_COINS = {"xyz:EUR", "xyz:GBP", "xyz:JPY", "xyz:KRW"}


def iter_jsonl(paths: list[Path]):
    for path in paths:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def load_metric_rows(paths: list[Path], coins: set[str] | None = None) -> pd.DataFrame:
    rows = []
    for snap in iter_jsonl(paths):
        try:
            ts = pd.Timestamp(snap["ts"])
        except (KeyError, TypeError, ValueError):
            continue
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        for asset in snap.get("assets") or []:
            coin = str(asset.get("coin") or "")
            if coins is not None and coin not in coins:
                continue
            try:
                premium = float(asset.get("premium"))
            except (TypeError, ValueError):
                premium = np.nan
            try:
                impact_premium = 0.5 * (float(asset["impact_bid"]) + float(asset["impact_ask"])) / float(asset["oracle_price"]) - 1.0
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                impact_premium = np.nan
            if not np.isfinite(premium) and not np.isfinite(impact_premium):
                continue
            rows.append({
                "time": ts.tz_convert("UTC"),
                "coin": coin,
                "premium": premium,
                "impact_premium": impact_premium,
                "effective_premium": premium if np.isfinite(premium) else impact_premium,
                "funding_context": None if asset.get("funding_1h") is None else float(asset["funding_1h"]),
            })
    if not rows:
        return pd.DataFrame(columns=["time", "coin", "premium", "impact_premium", "effective_premium", "funding_context"])
    return pd.DataFrame(rows).sort_values("time")


def load_funding_rows(paths: list[Path], coins: set[str] | None = None) -> pd.DataFrame:
    rows = []
    seen = set()
    for row in iter_jsonl(paths):
        coin = str(row.get("coin") or "")
        if coins is not None and coin not in coins:
            continue
        try:
            ts = pd.to_datetime(int(row["time_ms"]), unit="ms", utc=True)
            rate = float(row["funding_rate"])
        except (KeyError, TypeError, ValueError):
            continue
        key = (coin, int(row["time_ms"]))
        if key in seen:
            continue
        seen.add(key)
        rows.append({"settlement_time": ts, "settlement_hour": ts.floor("h"), "coin": coin, "actual_rate": rate})
    if not rows:
        return pd.DataFrame(columns=["settlement_time", "settlement_hour", "coin", "actual_rate"])
    return pd.DataFrame(rows).sort_values("settlement_time")


def xyz_formula(premium: float, interest_8h: float = 0.0001, clamp_8h: float = 0.0003, multiplier: float = 0.5) -> float:
    adjustment = min(max(interest_8h - premium, -clamp_8h), clamp_8h)
    return multiplier * (premium + adjustment) / 8.0


def evaluate_settlements(metrics: pd.DataFrame, funding: pd.DataFrame, min_samples: int = 45) -> list[dict]:
    rows = []
    for settlement in funding.itertuples(index=False):
        coin_rows = metrics[metrics["coin"] == settlement.coin]
        start = settlement.settlement_hour - pd.Timedelta(hours=1)
        window = coin_rows[(coin_rows["time"] >= start) & (coin_rows["time"] < settlement.settlement_hour)]
        if len(window) < int(min_samples):
            rows.append({
                "coin": settlement.coin,
                "settlement_hour": settlement.settlement_hour.isoformat(),
                "actual_rate": settlement.actual_rate,
                "sample_count": int(len(window)),
                "status": "insufficient_samples",
            })
            continue
        premium_source = window["effective_premium"].dropna()
        if premium_source.empty:
            rows.append({
                "coin": settlement.coin,
                "settlement_hour": settlement.settlement_hour.isoformat(),
                "actual_rate": settlement.actual_rate,
                "sample_count": 0,
                "status": "missing_premium",
            })
            continue
        interest = 0.0 if settlement.coin in ZERO_INTEREST_COINS else 0.0001
        premium = float(premium_source.mean())
        predicted = xyz_formula(premium, interest_8h=interest)
        context_values = window["funding_context"].dropna()
        rows.append({
            "coin": settlement.coin,
            "settlement_hour": settlement.settlement_hour.isoformat(),
            "actual_rate": settlement.actual_rate,
            "sample_count": int(len(premium_source)),
            "status": "evaluated",
            "mean_premium": premium,
            "mean_impact_premium": float(window["impact_premium"].dropna().mean()) if not window["impact_premium"].dropna().empty else None,
            "premium_std": float(premium_source.std()) if len(premium_source) > 1 else 0.0,
            "predicted_rate": predicted,
            "prediction_error": predicted - settlement.actual_rate,
            "abs_prediction_error": abs(predicted - settlement.actual_rate),
            "last_context_funding": None if context_values.empty else float(context_values.iloc[-1]),
            "last_context_error": None if context_values.empty else float(context_values.iloc[-1]) - settlement.actual_rate,
            "abs_last_context_error": None if context_values.empty else abs(float(context_values.iloc[-1]) - settlement.actual_rate),
        })
    return rows


def add_persistence(rows: list[dict]) -> list[dict]:
    by_coin: dict[str, list[dict]] = {}
    for row in sorted(rows, key=lambda x: (x["coin"], x["settlement_hour"])):
        history = by_coin.setdefault(row["coin"], [])
        if row.get("status") == "evaluated" and history:
            previous = history[-1]["actual_rate"]
            row["persistence_prediction"] = previous
            row["persistence_error"] = previous - row["actual_rate"]
            row["abs_persistence_error"] = abs(row["persistence_error"])
        if row.get("actual_rate") is not None:
            history.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    def mean_abs(key):
        vals = [row[key] for row in evaluated if row.get(key) is not None]
        return None if not vals else float(np.mean(vals))
    errors = [row["prediction_error"] for row in evaluated]
    paired = [row for row in evaluated if row.get("abs_persistence_error") is not None]
    return {
        "settlement_count": len(rows),
        "evaluated_count": len(evaluated),
        "formula_mae": mean_abs("abs_prediction_error"),
        "formula_bias": None if not errors else float(np.mean(errors)),
        "formula_max_abs_error": None if not errors else float(np.max(np.abs(errors))),
        "persistence_mae": mean_abs("abs_persistence_error"),
        "paired_count": len(paired),
        "paired_formula_mae": None if not paired else float(np.mean([row["abs_prediction_error"] for row in paired])),
        "paired_persistence_mae": None if not paired else float(np.mean([row["abs_persistence_error"] for row in paired])),
        "last_context_mae": mean_abs("abs_last_context_error"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-paths", nargs="+", required=True)
    parser.add_argument("--funding-paths", nargs="+", required=True)
    parser.add_argument("--coins", nargs="*", default=None)
    parser.add_argument("--min-samples", type=int, default=45)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    coins = None if not args.coins else {str(x) for x in args.coins}
    metrics = load_metric_rows([Path(x) for x in args.metrics_paths], coins)
    funding = load_funding_rows([Path(x) for x in args.funding_paths], coins)
    rows = add_persistence(evaluate_settlements(metrics, funding, args.min_samples))
    payload = {
        "research_only": True,
        "live_trading_authorized": False,
        "method": "mean venue premium samples in the preceding hour passed through documented xyz funding formula; one-minute tape approximates the venue's higher-frequency average",
        "formula": "0.5 * (P + clamp(0.0001 - P, -0.0003, 0.0003)) / 8 for ordinary xyz markets; zero interest input for xyz FX coins",
        "summary": summarize(rows),
        "settlements": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
