"""Validate maker-execution markouts from public Binance futures archives.

The measurement follows the standard net entry-markout identity used in maker
adverse-selection research: for maker side +1 (passive buy) or -1 (passive
sell), net markout at horizon tau is side * (mid(t+tau) / fill_price - 1).
Binance aggTrades provide the exchange aggressor flag. The public bookDepth
archive does not expose best bid/ask, so the midpoint proxy is the average of
the volume-weighted executable prices inside +/-0.2% depth bands. This is a
centered approximation, not a queue-position simulator: fill probability,
priority, inventory, exit cost, and exact best-touch capture remain outside
this measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE_BASE = "https://data.binance.vision/data/futures/um/daily"
DEFAULT_HORIZONS_SECONDS = (30, 60, 300)


def archive_url(kind: str, symbol: str, date: str) -> str:
    return f"{ARCHIVE_BASE}/{kind}/{symbol}/{symbol}-{kind}-{date}.zip"


def download_archive(kind: str, symbol: str, date: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{symbol}-{kind}-{date}.zip"
    if out.exists() and out.stat().st_size > 0:
        return out
    url = archive_url(kind, symbol, date)
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 - fixed public archive URL
        payload = response.read()
    if not zipfile.is_zipfile(BytesIO(payload)):
        raise RuntimeError(f"archive is not a zip file: {url}")
    out.write_bytes(payload)
    return out


def _read_archive_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_agg_trades(path: Path) -> pd.DataFrame:
    trades = _read_archive_csv(path)
    required = {"agg_trade_id", "price", "quantity", "transact_time", "is_buyer_maker"}
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"aggTrades archive missing columns: {sorted(missing)}")
    trades = trades.sort_values(["transact_time", "agg_trade_id"]).reset_index(drop=True)
    trades["price"] = pd.to_numeric(trades["price"], errors="coerce")
    trades["quantity"] = pd.to_numeric(trades["quantity"], errors="coerce")
    trades["transact_time"] = pd.to_numeric(trades["transact_time"], errors="coerce")
    trades = trades.dropna(subset=["price", "quantity", "transact_time"])
    return trades[(trades["price"] > 0.0) & (trades["quantity"] > 0.0)].reset_index(drop=True)


def load_depth_midpoints(path: Path, band_pct: float = 0.2) -> pd.Series:
    depth = _read_archive_csv(path)
    required = {"timestamp", "percentage", "depth", "notional"}
    missing = required - set(depth.columns)
    if missing:
        raise ValueError(f"bookDepth archive missing columns: {sorted(missing)}")
    depth["percentage"] = pd.to_numeric(depth["percentage"], errors="coerce")
    depth["depth"] = pd.to_numeric(depth["depth"], errors="coerce")
    depth["notional"] = pd.to_numeric(depth["notional"], errors="coerce")
    pivot = depth.pivot(index="timestamp", columns="percentage", values=["depth", "notional"])
    try:
        bid_depth = pivot[("depth", -float(band_pct))]
        ask_depth = pivot[("depth", float(band_pct))]
        bid_notional = pivot[("notional", -float(band_pct))]
        ask_notional = pivot[("notional", float(band_pct))]
    except KeyError as exc:
        raise ValueError(f"bookDepth archive missing +/-{band_pct}% bands") from exc
    bid_vwap = bid_notional / bid_depth.replace(0.0, np.nan)
    ask_vwap = ask_notional / ask_depth.replace(0.0, np.nan)
    midpoint = ((bid_vwap + ask_vwap) / 2.0).dropna().sort_index()
    midpoint.index = pd.to_datetime(midpoint.index)
    return midpoint


def passive_side(is_buyer_maker: pd.Series | np.ndarray) -> np.ndarray:
    """+1 for a passive buy fill, -1 for a passive sell fill."""
    return np.where(np.asarray(is_buyer_maker).astype(bool), 1.0, -1.0)


def future_mid_markouts(
    trades: pd.DataFrame,
    midpoints: pd.Series,
    horizons_seconds: tuple[int, ...] = DEFAULT_HORIZONS_SECONDS,
    max_snapshot_delay_seconds: int = 30,
) -> pd.DataFrame:
    """Net maker markout in basis points for every trade with a future midpoint."""
    if midpoints.empty or trades.empty:
        return pd.DataFrame(columns=["horizon_seconds", "markout_bps", "passive_side", "notional", "snapshot_delay_seconds"])
    midpoint_times_ms = midpoints.index.to_numpy(dtype="datetime64[ms]").astype(np.int64)
    midpoint_values = midpoints.to_numpy(dtype=float)
    times = trades["transact_time"].to_numpy(dtype=np.int64)
    prices = trades["price"].to_numpy(dtype=float)
    quantities = trades["quantity"].to_numpy(dtype=float)
    sides = passive_side(trades["is_buyer_maker"])
    rows = []
    for horizon in horizons_seconds:
        targets = times + int(horizon) * 1000
        positions = np.searchsorted(midpoint_times_ms, targets, side="left")
        valid = positions < len(midpoint_values)
        delay_ms = np.full(len(trades), np.nan)
        delay_ms[valid] = midpoint_times_ms[positions[valid]] - targets[valid]
        valid = valid & (delay_ms <= int(max_snapshot_delay_seconds) * 1000)
        future_mid = np.full(len(trades), np.nan)
        future_mid[valid] = midpoint_values[positions[valid]]
        markout = sides * (future_mid / prices - 1.0) * 10_000.0
        rows.append(pd.DataFrame({
            "horizon_seconds": int(horizon),
            "markout_bps": markout[valid],
            "passive_side": sides[valid],
            "notional": prices[valid] * quantities[valid],
            "snapshot_delay_seconds": delay_ms[valid] / 1000.0,
        }))
    if not rows:
        return pd.DataFrame(columns=["horizon_seconds", "markout_bps", "passive_side", "notional", "snapshot_delay_seconds"])
    return pd.concat(rows, ignore_index=True).dropna(subset=["markout_bps"])


def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def summarize_markouts(markouts: pd.DataFrame) -> list[dict]:
    summaries = []
    for horizon, group in markouts.groupby("horizon_seconds"):
        values = group["markout_bps"].to_numpy(dtype=float)
        notional = group["notional"].to_numpy(dtype=float)
        buy = group.loc[group["passive_side"] > 0, "markout_bps"]
        sell = group.loc[group["passive_side"] < 0, "markout_bps"]
        weighted = float(np.sum(values * notional) / notional.sum()) if notional.sum() else np.nan
        side_balanced = float((buy.mean() + sell.mean()) / 2.0) if len(buy) and len(sell) else np.nan
        summaries.append({
            "horizon_seconds": int(horizon),
            "fills": int(len(group)),
            "mean_bps": finite_or_none(np.mean(values)),
            "median_bps": finite_or_none(np.median(values)),
            "notional_weighted_mean_bps": finite_or_none(weighted),
            "passive_buy_mean_bps": finite_or_none(buy.mean()) if len(buy) else None,
            "passive_sell_mean_bps": finite_or_none(sell.mean()) if len(sell) else None,
            "side_balanced_mean_bps": finite_or_none(side_balanced),
            "positive_fraction": finite_or_none((values > 0.0).mean()),
            "median_snapshot_delay_seconds": finite_or_none(group["snapshot_delay_seconds"].median()) if "snapshot_delay_seconds" in group else None,
            "max_snapshot_delay_seconds": finite_or_none(group["snapshot_delay_seconds"].max()) if "snapshot_delay_seconds" in group else None,
        })
    return sorted(summaries, key=lambda row: row["horizon_seconds"])


def validate_symbol(symbol: str, date: str, cache_dir: Path, horizons_seconds: tuple[int, ...]) -> dict:
    agg_path = download_archive("aggTrades", symbol, date, cache_dir / "aggTrades")
    depth_path = download_archive("bookDepth", symbol, date, cache_dir / "bookDepth")
    trades = load_agg_trades(agg_path)
    midpoints = load_depth_midpoints(depth_path)
    markouts = future_mid_markouts(trades, midpoints, horizons_seconds)
    return {
        "symbol": symbol,
        "date": date,
        "trade_count": int(len(trades)),
        "midpoint_count": int(len(midpoints)),
        "markouts": summarize_markouts(markouts),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--date", required=True, help="UTC archive date, YYYY-MM-DD")
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/binance_execution_archives"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--horizons", default="30,60,300")
    args = parser.parse_args()
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    rows = []
    for symbol in args.symbols:
        rows.append(validate_symbol(symbol.upper(), args.date, args.cache_dir, horizons))
    result = {
        "research_only": True,
        "date": args.date,
        "midpoint_method": "average of +/-0.2% bookDepth volume-weighted executable prices; not exact best-touch mid",
        "queue_model": "none: every aggressor-signed trade is measured as a conditional passive fill; fill probability and queue priority are not modeled",
        "results": rows,
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
