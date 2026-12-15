"""Out-of-regime validation of funding forecasts around Binance's December rule change."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.freeze_binance_funding_forecast_shadow import train_funding_forecast_model
from scripts.freeze_binance_samevenue_shadow import robust_median_spot_volume
from scripts.validate_binance_funding_forecast import (
    FEATURE_COLUMNS,
    build_weekly_funding_features,
    json_safe,
    load_panels,
    monthly_premium_frame,
    spot_volume_frame,
)
from scripts.validate_binance_samevenue_carry import LEVERAGED_OR_INVERSE_SYMBOLS


def evaluate_forecast_boundaries(
    root: Path,
    universe_path: Path,
    eval_end: pd.Timestamp,
    boundaries: list[pd.Timestamp],
    *,
    train_end: pd.Timestamp = pd.Timestamp("2026-12-01"),
    min_median_spot_volume: float = 100_000.0,
) -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    panels = load_panels(root, symbols, pd.Timestamp("2026-06-01"), eval_end)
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
    train = build_weekly_funding_features(panels, volume_frames, train_boundaries, premium_frames, include_target=True)
    test = build_weekly_funding_features(panels, volume_frames, boundaries, premium_frames, include_target=True)
    rows = []
    selections = {}
    train_rows_by_boundary = {}
    for boundary, group in test.groupby("boundary"):
        # A training row's target spans seven days after its boundary. Even when
        # the caller supplies a later train_end, a row whose outcome was not
        # complete by the scored decision boundary must remain invisible.
        usable_train = train[train["boundary"] + pd.Timedelta(days=7) <= pd.Timestamp(boundary)]
        train_coverage = usable_train["target_coverage"] if "target_coverage" in usable_train else pd.Series(1.0, index=usable_train.index)
        outcome_train = usable_train[usable_train["target"].notna() & (train_coverage >= 0.60)]
        if outcome_train["boundary"].nunique() < 6:
            continue
        model, used_train = train_funding_forecast_model(usable_train)
        train_rows_by_boundary[pd.Timestamp(boundary).isoformat()] = int(len(used_train))
        group = group.copy()
        group["prediction"] = model.predict(group[FEATURE_COLUMNS])
        liquidity = {
            base: robust_median_spot_volume(root, base, pd.Timestamp(boundary))
            for base in group["symbol"]
        }
        group["median_spot_volume"] = group["symbol"].map(liquidity)
        group["production_eligible"] = (
            ~group["symbol"].isin(LEVERAGED_OR_INVERSE_SYMBOLS)
        ) & (group["median_spot_volume"] >= float(min_median_spot_volume))
        boundary_key = pd.Timestamp(boundary).isoformat()
        selections[boundary_key] = {
            "model_top8_all": group.nlargest(8, "prediction")[[
                "symbol", "prediction", "fund7", "target", "target_coverage", "production_eligible"
            ]].to_dict("records"),
            "model_top8_production_eligible": group[group["production_eligible"]].nlargest(8, "prediction")[[
                "symbol", "prediction", "fund7", "target", "target_coverage", "median_spot_volume"
            ]].to_dict("records"),
        }
        for universe_name, frame in [("all", group), ("production_eligible", group[group["production_eligible"]])]:
            if len(frame) < 5 or int(frame["target"].notna().sum()) == 0:
                continue
            target_eval = frame["target"].fillna(0.0)
            for model_name, column in [("mechanism_ridge", "prediction"), ("trailing14", "fund14")]:
                top = frame.nlargest(5, column)
                rows.append({
                    "boundary": boundary_key,
                    "universe": universe_name,
                    "model": model_name,
                    "symbols": int(len(frame)),
                    "rank_ic": float(frame[column].corr(target_eval, method="spearman")),
                    "top5_future_funding": float(target_eval.loc[top.index].mean()),
                    "mean_target_coverage": float(frame["target_coverage"].mean()),
                    "missing_target_symbols": int(frame["target"].isna().sum()),
                })
    return json_safe({
        "eval_end": str(eval_end),
        "train_end": str(train_end),
        "train_rows_by_boundary": train_rows_by_boundary,
        "test_rows": int(len(test)),
        "boundaries": [str(x) for x in boundaries],
        "results": rows,
        "selections": selections,
        "caveat": "small post-rule-change sample; the December 10 week is partial, reconstructed funding excludes caps/dividend adjustments, and funding targets omit price/markout risk",
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--eval-end", default="2026-12-15")
    ap.add_argument("--train-end", default="2026-12-01")
    ap.add_argument("--boundaries", default="2026-12-03,2026-12-10")
    ap.add_argument("--out", default="artifacts/research_loop/binance_funding_regime_shift_validation.json")
    args = ap.parse_args()
    boundaries = [pd.Timestamp(x.strip()) for x in args.boundaries.split(",") if x.strip()]
    result = evaluate_forecast_boundaries(
        Path(args.artifact_root), Path(args.universe), pd.Timestamp(args.eval_end), boundaries,
        train_end=pd.Timestamp(args.train_end),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["results"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
