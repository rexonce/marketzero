"""Validate causal order-flow predictability in forward Binance execution captures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_execution_stream import load_stream_rows


def build_order_flow_observations(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    feature_windows_seconds: tuple[int, ...] = (5, 10, 30, 60),
    horizons_seconds: tuple[int, ...] = (5, 30, 60, 300),
    max_future_delay_seconds: float = 10.0,
) -> pd.DataFrame:
    """Create quote-time causal order-flow features and strict future-mid labels."""
    rows = []
    if quotes.empty:
        return pd.DataFrame()
    trades_by_symbol = {
        symbol: group.sort_values(["transact_time", "agg_trade_id"])
        for symbol, group in trades.groupby("symbol")
    } if not trades.empty else {}
    for symbol, quote_group in quotes.groupby("symbol"):
        quote_group = quote_group.sort_values(["recv_ms", "time_ms"]) if "recv_ms" in quote_group else quote_group.sort_values("time_ms")
        quote_times = quote_group["recv_ms"].to_numpy(dtype=np.int64) if "recv_ms" in quote_group else quote_group["time_ms"].to_numpy(dtype=np.int64)
        mids = quote_group["mid"].to_numpy(dtype=float)
        bid_qty = quote_group["bid_qty"].to_numpy(dtype=float)
        ask_qty = quote_group["ask_qty"].to_numpy(dtype=float)
        depth_den = bid_qty + ask_qty
        depth_imb = np.where(depth_den > 0.0, (bid_qty - ask_qty) / depth_den, np.nan)
        spread_bps = (quote_group["ask"].to_numpy(dtype=float) - quote_group["bid"].to_numpy(dtype=float)) / mids * 10_000.0
        trade_group = trades_by_symbol.get(symbol)
        if trade_group is None or trade_group.empty:
            trade_times = np.array([], dtype=np.int64)
            signed_qty = np.array([], dtype=float)
            signed_count = np.array([], dtype=float)
            qty = np.array([], dtype=float)
        else:
            if "recv_ms" in trade_group:
                trade_group = trade_group.sort_values(["recv_ms", "transact_time", "agg_trade_id"])
            trade_times = trade_group["recv_ms"].to_numpy(dtype=np.int64) if "recv_ms" in trade_group else trade_group["transact_time"].to_numpy(dtype=np.int64)
            aggressive_sign = np.where(trade_group["is_buyer_maker"].to_numpy(dtype=bool), -1.0, 1.0)
            qty = trade_group["quantity"].to_numpy(dtype=float)
            signed_qty = aggressive_sign * qty
            signed_count = aggressive_sign
        base = pd.DataFrame({
            "symbol": symbol,
            "time_ms": quote_group["time_ms"].to_numpy(dtype=np.int64),
            "observation_ms": quote_times,
            "mid": mids,
            "spread_bps": spread_bps,
            "depth_imbalance": depth_imb,
        })
        for window in feature_windows_seconds:
            width_ms = int(window) * 1000
            end = np.searchsorted(trade_times, quote_times, side="left")
            start = np.searchsorted(trade_times, quote_times - width_ms, side="left")
            counts = end - start
            cum_q = np.concatenate([[0.0], np.cumsum(qty)])
            cum_sv = np.concatenate([[0.0], np.cumsum(signed_qty)])
            cum_sn = np.concatenate([[0.0], np.cumsum(signed_count)])
            volumes = cum_q[end] - cum_q[start]
            signed_volumes = cum_sv[end] - cum_sv[start]
            signed_counts = cum_sn[end] - cum_sn[start]
            obi = np.full(len(base), np.nan)
            np.divide(signed_volumes, volumes, out=obi, where=volumes > 0.0)
            count_imb = np.full(len(base), np.nan)
            np.divide(signed_counts, counts, out=count_imb, where=counts > 0)
            base[f"obi_{window}s"] = obi
            base[f"count_imbalance_{window}s"] = count_imb
            base[f"volume_intensity_{window}s"] = volumes / float(window)
            base[f"trade_count_{window}s"] = counts
        for horizon in horizons_seconds:
            targets = quote_times + int(horizon) * 1000
            pos = np.searchsorted(quote_times, targets, side="left")
            valid = pos < len(quote_times)
            delays = np.full(len(quote_times), np.nan)
            future_mid = np.full(len(quote_times), np.nan)
            valid_pos = pos[valid]
            delays[valid] = quote_times[valid_pos] - targets[valid]
            future_mid[valid] = mids[valid_pos]
            valid &= delays <= float(max_future_delay_seconds) * 1000.0
            out = np.full(len(quote_times), np.nan)
            out[valid] = future_mid[valid] / mids[valid] - 1.0
            base[f"fwd_{horizon}s"] = out
            # Spreads are aligned through the same target positions before the
            # delay filter so the executable round-trip cost uses the actual horizon quote.
            raw_valid = pos < len(quote_times)
            raw_positions = pos[raw_valid]
            future_spread_raw = np.full(len(quote_times), np.nan)
            future_spread_raw[raw_valid] = spread_bps[raw_positions]
            future_spread = np.where(valid, future_spread_raw, np.nan)
            base[f"fwd_{horizon}s_spread_bps"] = future_spread
        capture_candidates = [int(quote_times[0])] if len(quote_times) else []
        if len(trade_times):
            capture_candidates.append(int(trade_times[0]))
        capture_start = min(capture_candidates) if capture_candidates else 0
        complete_after = capture_start + int(max(feature_windows_seconds, default=0)) * 1000
        base = base.loc[base["observation_ms"] >= complete_after].copy()
        rows.append(base)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_order_flow_predictability(observations: pd.DataFrame, feature_columns: list[str] | None = None) -> list[dict]:
    if observations.empty:
        return []
    if feature_columns is None:
        feature_columns = sorted(
            [c for c in observations.columns if c.startswith(("obi_", "count_imbalance_", "volume_intensity_"))] + ["depth_imbalance"]
        )
    horizon_columns = sorted(
        [c for c in observations.columns if c.startswith("fwd_") and c.endswith("s") and c.removeprefix("fwd_").removesuffix("s").isdigit()],
        key=lambda c: int(c.removeprefix("fwd_").removesuffix("s")),
    )
    rows = []
    for symbol, group in observations.groupby("symbol"):
        for feature in feature_columns:
            for horizon in horizon_columns:
                pair = group[[feature, horizon]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(pair) < 20 or pair[feature].nunique() < 2:
                    continue
                corr = spearmanr(pair[feature], pair[horizon]).statistic
                if not np.isfinite(corr):
                    continue
                rows.append({
                    "symbol": str(symbol),
                    "feature": feature,
                    "horizon": horizon,
                    "observations": int(len(pair)),
                    "spearman_ic": float(corr),
                    "mean_abs_forward_bps": float(pair[horizon].abs().mean() * 10_000.0),
                })
    return rows


def analyze_order_flow(paths: list[Path], feature_windows: tuple[int, ...], horizons: tuple[int, ...]) -> dict:
    quotes, trades = load_stream_rows(paths)
    observations = build_order_flow_observations(quotes, trades, feature_windows, horizons)
    return {
        "research_only": True,
        "quote_rows": int(len(quotes)),
        "trade_rows": int(len(trades)),
        "observation_rows": int(len(observations)),
        "method": "causal aggressor-signed trailing order-flow features at quote receipt times with strict future midpoint labels; rank IC is predictive evidence, not net execution PnL",
        "results": summarize_order_flow_predictability(observations),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--feature-windows", default="5,10,30,60")
    parser.add_argument("--horizons", default="5,30,60,300")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    feature_windows = tuple(int(x) for x in args.feature_windows.split(",") if x.strip())
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    result = analyze_order_flow(args.paths, feature_windows, horizons)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
