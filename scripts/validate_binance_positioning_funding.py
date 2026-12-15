"""Validate whether Binance positioning metrics predict future funding cross-sectionally."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_samevenue_carry import SYMBOLS, load_pair

def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


FEATURES = [
    "sum_open_interest_value", "oi_chg24", "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio", "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio", "fund_now",
]


def load_metrics(root: Path, base: str) -> pd.DataFrame:
    path = root / "binance_equity_metrics" / f"{base.lower()}usdt_metrics.parquet"
    df = pd.read_parquet(path)
    if "create_time" in df.columns:
        df = df.set_index("create_time")
    return df.sort_index()


def metrics_feature_row(metrics: pd.DataFrame, settlement: pd.Timestamp,
                        lag: pd.Timedelta) -> pd.Series | None:
    """Feature row using only a lagged metrics snapshot, conservative for delayed archives."""
    asof = pd.Timestamp(settlement) - lag
    loc = metrics.index.searchsorted(asof, side="right") - 1
    if loc < 0:
        return None
    row = metrics.iloc[loc].copy()
    prior_loc = metrics.index.searchsorted(asof - pd.Timedelta(hours=24), side="right") - 1
    if prior_loc >= 0 and float(metrics["sum_open_interest_value"].iloc[prior_loc]) != 0.0:
        row["oi_chg24"] = float(row["sum_open_interest_value"]) / float(metrics["sum_open_interest_value"].iloc[prior_loc]) - 1.0
    else:
        row["oi_chg24"] = np.nan
    return row


def build_funding_positioning_panel(root: Path, symbols: list[str], lag: pd.Timedelta) -> pd.DataFrame:
    rows = []
    for base in symbols:
        try:
            _, funding = load_pair(root, base, {})
            metrics = load_metrics(root, base)
        except Exception:
            continue
        funding = funding.copy()
        funding["time"] = pd.to_datetime(pd.to_numeric(funding["calc_time"]), unit="ms").dt.floor("min")
        funding["funding_rate"] = pd.to_numeric(funding["last_funding_rate"], errors="coerce")
        funding = funding.dropna(subset=["funding_rate"]).drop_duplicates("time").sort_values("time").reset_index(drop=True)
        for i, event in funding.iloc[:-1].iterrows():
            features = metrics_feature_row(metrics, event["time"], lag)
            if features is None:
                continue
            out = features.to_dict()
            out.update({
                "symbol": base,
                "settlement": event["time"],
                "fund_now": float(event["funding_rate"]),
                "fund_next": float(funding.iloc[i + 1]["funding_rate"]),
                "target_settlement": funding.iloc[i + 1]["time"],
            })
            rows.append(out)
    return pd.DataFrame(rows)


def cross_sectional_spearman(df: pd.DataFrame, feature: str, target: str,
                             min_symbols: int = 8) -> tuple[float, float, int]:
    values = []
    for _, group in df.groupby("settlement"):
        z = group[[feature, target]].dropna()
        if len(z) < int(min_symbols):
            continue
        if z[feature].nunique() <= 2 or z[target].nunique() <= 2:
            continue
        value = z[feature].rank().corr(z[target].rank())
        if np.isfinite(value):
            values.append(float(value))
    if not values:
        return float("nan"), float("nan"), 0
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std() / np.sqrt(len(arr))), int(len(arr))


def summarize(panel: pd.DataFrame) -> dict:
    out = {}
    for target in ["fund_now", "fund_next"]:
        target_rows = {}
        boundary_column = "target_settlement" if target == "fund_next" else "settlement"
        for label, part in [
            ("all", panel),
            ("pre_december", panel[panel[boundary_column] < pd.Timestamp("2026-12-01")]),
            ("december_reconstructed_unverified", panel[panel[boundary_column] >= pd.Timestamp("2026-12-01")]),
        ]:
            feature_rows = {}
            for feature in FEATURES:
                if feature == target:
                    feature_rows[feature] = {"mean_ic": 1.0, "se": 0.0, "settlements": None}
                    continue
                mean, se, n = cross_sectional_spearman(part, feature, target)
                feature_rows[feature] = {"mean_ic": finite_or_none(mean), "se": finite_or_none(se), "settlements": n}
            target_rows[label] = feature_rows
        out[target] = target_rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_positioning_funding_validation.json")
    args = ap.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    root = Path(args.artifact_root)
    result = {
        "caveat": "cross-sectional funding prediction only, not trading PnL; December funding is reconstructed and unverified; metrics archives are daily-delayed public data",
        "symbols": symbols,
        "lagged_24h5min": None,
    }
    # Binance publishes these metrics as delayed daily archives. A five-minute
    # measurement-time lag is therefore not a causal input feed, so the only
    # reported validation uses a full publication-conservative 24h delay.
    for key, lag in [
        ("lagged_24h5min", pd.Timedelta(days=1, minutes=5)),
    ]:
        panel = build_funding_positioning_panel(root, symbols, lag)
        result[key] = {
            "rows": int(len(panel)),
            "settlement_count": int(panel["settlement"].nunique()) if len(panel) else 0,
            "ic": summarize(panel) if len(panel) else {},
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        "rows_24h": result["lagged_24h5min"]["rows"],
        "next_funding_toptrader_ic_24h": result["lagged_24h5min"]["ic"]["fund_next"]["all"]["sum_toptrader_long_short_ratio"],
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
