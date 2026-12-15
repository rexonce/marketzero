"""Validate reconstructed Binance equity-perp funding against public funding archives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate_symbol(root: Path, symbol: str) -> dict:
    actual_path = root / "binance_equity_futures" / f"{symbol.lower()}_funding.csv"
    recon_path = root / "binance_equity_funding_reconstructed" / f"{symbol.lower()}_funding_reconstructed.csv"
    actual = pd.read_csv(actual_path)
    recon = pd.read_csv(recon_path)
    actual["time"] = pd.to_datetime(pd.to_numeric(actual["calc_time"]), unit="ms").dt.floor("min")
    recon["time"] = pd.to_datetime(pd.to_numeric(recon["calc_time"]), unit="ms").dt.floor("min")
    merged = actual.merge(
        recon[["time", "last_funding_rate", "average_premium_index", "coverage"]],
        on="time",
        how="inner",
        suffixes=("_actual", "_reconstructed"),
    )
    # Binance announced that an ATS outage removed 2026-10-21 03:46-06:30 UTC
    # premium observations from the 08:00 funding calculation for all US-equity
    # TradFi perps. The archive contains the raw premium tape but not enough
    # information to reproduce that manual exclusion, so this one documented
    # operational settlement is excluded from reconstruction scoring.
    merged = merged[merged["time"] != pd.Timestamp("2026-10-21 08:00")].copy()
    if not len(merged):
        return {"symbol": symbol, "error": "no overlapping reconstructed/actual funding rows"}
    err = merged["last_funding_rate_reconstructed"] - merged["last_funding_rate_actual"]
    correlation = merged["last_funding_rate_reconstructed"].corr(merged["last_funding_rate_actual"])
    correlation = float(correlation) if np.isfinite(correlation) else None
    return {
        "symbol": symbol,
        "rows": int(len(merged)),
        "mae_bp": float((err.abs() * 1e4).mean()),
        "max_abs_error_bp": float((err.abs() * 1e4).max()),
        "bias_bp": float((err * 1e4).mean()),
        "correlation": correlation,
        "within_archive_rounding_0p01bp": float((err.abs() <= 1e-6 + 1e-12).mean()),
        "mean_coverage": float(merged["coverage"].mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_premium_reconstruction_validation.json")
    args = ap.parse_args()
    root = Path(args.artifact_root)
    rows = [validate_symbol(root, symbol) for symbol in args.symbols]
    valid = [x for x in rows if "error" not in x]
    result = {
        "method": "zero-interest TradFi funding scenario, linearly weighted trailing 8h premium using 1m OHLC means",
        "excluded_operational_settlements": ["2026-10-21 08:00:00 UTC ATS outage premium exclusion"],
        "caveat": "public archives are delayed; validation does not imply realtime forecast availability or include funding caps/special dividend funding",
        "symbols": rows,
    }
    if valid:
        result["aggregate"] = {
            "mean_mae_bp": float(np.mean([x["mae_bp"] for x in valid])),
            "mean_correlation": float(np.mean([x["correlation"] for x in valid if x["correlation"] is not None])) if any(x["correlation"] is not None for x in valid) else None,
            "mean_within_archive_rounding": float(np.mean([x["within_archive_rounding_0p01bp"] for x in valid])),
            "rows": int(sum(x["rows"] for x in valid)),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result.get("aggregate", result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
