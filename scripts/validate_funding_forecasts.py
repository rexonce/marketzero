"""Validate causal OKX premium-based funding forecasts against settlements."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketzero.okx_data import reconstruct_weighted_funding_rates


def forecast_settlement_errors(
    reconstructed: pd.DataFrame,
    funding: pd.DataFrame,
    *,
    offsets_hours: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0),
) -> pd.DataFrame:
    """Compare the latest reconstructed funding rate before each horizon offset."""
    rate_col = "funding_rate" if "funding_rate" in funding else "last_funding_rate"
    rows: list[dict] = []
    recon = reconstructed.sort_values("calc_time").reset_index(drop=True)
    times = recon["calc_time"]
    for _, event in funding.sort_values("calc_time").iterrows():
        settle = pd.Timestamp(event["calc_time"])
        actual = float(event[rate_col])
        for hours in offsets_hours:
            cutoff = settle - pd.Timedelta(hours=float(hours))
            loc = times.searchsorted(cutoff, side="right") - 1
            if loc < 0:
                continue
            obs = recon.iloc[int(loc)]
            rows.append({
                "settle_time": settle,
                "offset_hours": float(hours),
                "forecast": float(obs["funding_rate"]),
                "actual": actual,
                "coverage": float(obs.get("coverage", 1.0)),
            })
    columns = ["settle_time", "offset_hours", "forecast", "actual", "coverage"]
    return pd.DataFrame(rows, columns=columns)


def summarize_forecast_errors(errors: pd.DataFrame, *, min_coverage: float = 0.95) -> list[dict]:
    out: list[dict] = []
    for offset, part in errors.groupby("offset_hours"):
        part = part[part["coverage"] >= float(min_coverage)]
        if not len(part):
            continue
        err = part["forecast"] - part["actual"]
        corr = part["forecast"].corr(part["actual"]) if len(part) > 2 else np.nan
        out.append({
            "offset_hours": float(offset),
            "n": int(len(part)),
            "mae_bps": float(err.abs().mean() * 1e4),
            "rmse_bps": float(np.sqrt((err ** 2).mean()) * 1e4),
            "bias_bps": float(err.mean() * 1e4),
            "corr": float(corr) if np.isfinite(corr) else None,
            "sign_accuracy": float((np.sign(part["forecast"]) == np.sign(part["actual"])).mean()),
            "mean_abs_actual_bps": float(part["actual"].abs().mean() * 1e4),
        })
    return out


def load_symbol_frames(premium_dir: Path, funding_dir: Path, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    premium = pd.read_parquet(premium_dir / f"{symbol.lower()}_premium.parquet")
    base = symbol.upper().removesuffix("USDT")
    funding = pd.read_csv(funding_dir / f"{base.lower()}usdt_funding.csv", parse_dates=["calc_time"])
    return premium, funding


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--premium-dir", default="artifacts/okx_premium_history")
    ap.add_argument("--funding-dir", default="artifacts/okx_equity_commodity_funding_archive")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--output", default="artifacts/research_loop/funding_forecast_validation.json")
    args = ap.parse_args()
    premium_dir = Path(args.premium_dir)
    funding_dir = Path(args.funding_dir)
    requested = {x.strip().upper() for x in args.symbols.split(",") if x.strip()}
    rows = []
    for path in sorted(premium_dir.glob("*_premium.parquet")):
        symbol = path.name.removesuffix("_premium.parquet").upper()
        if requested and symbol not in requested:
            continue
        premium, funding = load_symbol_frames(premium_dir, funding_dir, symbol)
        recon = reconstruct_weighted_funding_rates(premium)
        errors = forecast_settlement_errors(recon, funding)
        errors = errors[
            (errors["settle_time"] >= premium["calc_time"].min())
            & (errors["settle_time"] <= premium["calc_time"].max())
        ]
        for item in summarize_forecast_errors(errors):
            item["symbol"] = symbol
            rows.append(item)
    aggregate = []
    if rows:
        combined = []
        for path in sorted(premium_dir.glob("*_premium.parquet")):
            symbol = path.name.removesuffix("_premium.parquet").upper()
            if requested and symbol not in requested:
                continue
            premium, funding = load_symbol_frames(premium_dir, funding_dir, symbol)
            recon = reconstruct_weighted_funding_rates(premium)
            errors = forecast_settlement_errors(recon, funding)
            errors = errors[
                (errors["settle_time"] >= premium["calc_time"].min())
                & (errors["settle_time"] <= premium["calc_time"].max())
            ]
            errors["symbol"] = symbol
            combined.append(errors)
        aggregate = summarize_forecast_errors(pd.concat(combined, ignore_index=True))
    payload = {"symbols": rows, "aggregate": aggregate}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"aggregate": aggregate, "output": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
