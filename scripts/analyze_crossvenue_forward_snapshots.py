"""Analyze forward OKX/Hyperliquid perp-perp snapshots without rewriting immutable rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COST_COLUMNS = ["okx_buy_cost_bps", "okx_sell_cost_bps", "hl_buy_cost_bps", "hl_sell_cost_bps"]


def numeric(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out if np.isfinite(out) else np.nan


def finite_or_none(value) -> float | None:
    value = numeric(value)
    return float(value) if np.isfinite(value) else None


def last_valid_numeric(frame: pd.DataFrame, column: str) -> float | None:
    values = pd.to_numeric(frame.get(column), errors="coerce") if column in frame else pd.Series(dtype=float)
    values = values.dropna()
    return float(values.iloc[-1]) if len(values) else None


def load_crossvenue_snapshots(path: Path, before: pd.Timestamp | None = None) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = pd.Timestamp(payload.get("ts"))
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC").tz_localize(None)
            if before is not None and not ts < pd.Timestamp(before):
                continue
            for asset in payload.get("assets", []):
                row = {"ts": ts, "symbol": asset.get("symbol"), "target_notional": payload.get("target_notional")}
                for key in [
                    "okx_hl_instant_spread_ann", "cross_basis_bps",
                    "okx_buy_cost_bps", "okx_sell_cost_bps", "hl_buy_cost_bps", "hl_sell_cost_bps",
                    "okx_cross_imr", "okx_cross_mmr", "okx_cross_max_leverage", "okx_cross_tier_max_size", "okx_cross_tier_error",
                    "okx_buy_complete", "okx_sell_complete", "hl_buy_complete", "hl_sell_complete",
                    "okx_settlement_state", "okx_funding_method", "hl_day_notional_volume",
                    "hl_growth_mode", "hl_deployer_fee_scale", "hl_last_fee_scale_change_time",
                ]:
                    row[key] = asset.get(key)
                rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.dropna(subset=["ts", "symbol"]).drop_duplicates(["ts", "symbol"], keep="last")
    return frame.sort_values(["symbol", "ts"]).reset_index(drop=True)


def base_fee_roundtrip_bps(hl_growth_mode: object) -> tuple[float, float, str]:
    """Base-tier open-plus-close fees on both venues, in basis points.

    Visible-book costs measure price impact only. OKX's published base TradFi
    schedule is 2bp maker / 5bp taker per trade. trade[XYZ] growth mode is
    0.3bp maker / 0.9bp taker per trade; non-growth HIP-3 markets are 3bp
    maker / 9bp taker. Unknown growth state intentionally uses the higher
    standard HIP-3 fee so validation does not silently assume a discount.
    """
    growth = str(hl_growth_mode or "disabled") == "enabled"
    okx_maker_per_trade = 2.0
    okx_taker_per_trade = 5.0
    hl_maker_per_trade = 0.3 if growth else 3.0
    hl_taker_per_trade = 0.9 if growth else 9.0
    maker = 2.0 * (okx_maker_per_trade + hl_maker_per_trade)
    taker = 2.0 * (okx_taker_per_trade + hl_taker_per_trade)
    return maker, taker, ("growth" if growth else "standard_or_unknown")


def summarize_symbol(group: pd.DataFrame) -> dict:
    group = group.sort_values("ts")
    spread = pd.to_numeric(group["okx_hl_instant_spread_ann"], errors="coerce")
    valid = group.loc[spread.notna()].copy()
    if valid.empty:
        return {"symbol": str(group["symbol"].iloc[0]), "snapshots": int(len(group)), "error": "no funding spread rows"}
    spread = pd.to_numeric(valid["okx_hl_instant_spread_ann"], errors="coerce")
    latest = valid.iloc[-1]
    latest_market = group.iloc[-1]
    latest_spread = float(spread.iloc[-1])
    fresh_spread = pd.notna(latest_market.get("okx_hl_instant_spread_ann"))
    spread_age_hours = (pd.Timestamp(latest_market["ts"]) - pd.Timestamp(latest["ts"])).total_seconds() / 3600.0
    complete_columns = ["okx_buy_complete", "okx_sell_complete", "hl_buy_complete", "hl_sell_complete"]
    visible_book_complete = all(bool(latest_market.get(column)) for column in complete_columns)
    positive_entry_bps = numeric(latest_market.get("okx_sell_cost_bps")) + numeric(latest_market.get("hl_buy_cost_bps"))
    reverse_entry_bps = numeric(latest_market.get("okx_buy_cost_bps")) + numeric(latest_market.get("hl_sell_cost_bps"))
    partial_visible_roundtrip_bps = positive_entry_bps + reverse_entry_bps
    visible_roundtrip_bps = partial_visible_roundtrip_bps if visible_book_complete else np.nan
    growth_values = group["hl_growth_mode"].dropna() if "hl_growth_mode" in group else pd.Series(dtype=object)
    hl_growth_mode = growth_values.iloc[-1] if len(growth_values) else None
    maker_fee_roundtrip_bps, taker_fee_roundtrip_bps, fee_mode = base_fee_roundtrip_bps(hl_growth_mode)
    taker_roundtrip_bps = visible_roundtrip_bps + taker_fee_roundtrip_bps if np.isfinite(visible_roundtrip_bps) else np.nan
    passive_fee_floor_bps = maker_fee_roundtrip_bps
    basis_bps = numeric(latest_market.get("cross_basis_bps"))
    basis_series = pd.to_numeric(group.set_index("ts")["cross_basis_bps"], errors="coerce").dropna()
    basis_values = basis_series.to_numpy(dtype=float)
    basis_mean = float(np.mean(basis_values)) if len(basis_values) else np.nan
    if len(basis_series):
        rounded = basis_series.copy()
        rounded.index = rounded.index.round("5min")
        slotted = rounded.groupby(level=0).median().sort_index()
        regular_basis = slotted.reindex(pd.date_range(slotted.index[0], slotted.index[-1], freq="5min"))
    else:
        regular_basis = pd.Series(dtype=float)
    smooth_basis = regular_basis.rolling(3, min_periods=3).median()
    smooth_mean_series = smooth_basis.rolling(72, min_periods=24).mean().shift(1)
    smooth_std_series = smooth_basis.rolling(72, min_periods=24).std().shift(1)
    smooth_basis_latest = float(smooth_basis.iloc[-1]) if len(smooth_basis) and np.isfinite(smooth_basis.iloc[-1]) else np.nan
    smooth_mean_latest = float(smooth_mean_series.iloc[-1]) if len(smooth_mean_series) and np.isfinite(smooth_mean_series.iloc[-1]) else np.nan
    smooth_std_latest = float(smooth_std_series.iloc[-1]) if len(smooth_std_series) and np.isfinite(smooth_std_series.iloc[-1]) else np.nan
    basis_level_reversion_coef = np.nan
    basis_half_life_steps = np.nan
    if len(basis_values) >= 10:
        lagged = basis_values[:-1]
        changes = np.diff(basis_values)
        if float(np.std(lagged)) > 1e-12:
            design = np.column_stack([np.ones(len(lagged)), lagged])
            try:
                basis_level_reversion_coef = float(np.linalg.lstsq(design, changes, rcond=None)[0][1])
                ar1_coef = 1.0 + basis_level_reversion_coef
                if 0.0 < ar1_coef < 1.0:
                    basis_half_life_steps = float(-np.log(2.0) / np.log(ar1_coef))
            except np.linalg.LinAlgError:
                pass
    positive_basis_convergence_bps = max(basis_bps, 0.0) if np.isfinite(basis_bps) else np.nan
    reverse_basis_convergence_bps = max(-basis_bps, 0.0) if np.isfinite(basis_bps) else np.nan
    positive_total_bps = visible_roundtrip_bps + positive_basis_convergence_bps
    reverse_total_bps = visible_roundtrip_bps + reverse_basis_convergence_bps
    direction = "short_okx_long_hl" if latest_spread >= 0.0 else "long_okx_short_hl"
    selected_roundtrip_bps = visible_roundtrip_bps
    selected_convergence_total_bps = positive_total_bps if latest_spread >= 0.0 else reverse_total_bps
    if np.isfinite(basis_bps) and np.isfinite(basis_mean):
        # For long-OKX/short-HL the relative PnL is approximately negative the
        # change in HL-minus-OKX basis; adverse mean reversion is therefore a
        # latest basis below its own persistent mean. The reverse position has
        # the opposite exposure. This is a transient stress diagnostic, unlike
        # the stricter zero-convergence stress above.
        if direction == "long_okx_short_hl":
            transient_basis_cost_bps = max(0.0, basis_mean - basis_bps)
        else:
            transient_basis_cost_bps = max(0.0, basis_bps - basis_mean)
    else:
        transient_basis_cost_bps = np.nan
    annual_fraction = abs(latest_spread)
    breakeven_days = (
        selected_roundtrip_bps / 10_000.0 / (annual_fraction / 365.0)
        if np.isfinite(selected_roundtrip_bps) and annual_fraction > 0.0 else np.nan
    )
    convergence_breakeven_days = (
        selected_convergence_total_bps / 10_000.0 / (annual_fraction / 365.0)
        if np.isfinite(selected_convergence_total_bps) and annual_fraction > 0.0 else np.nan
    )
    signs = np.sign(spread.to_numpy(dtype=float))
    same_sign = signs == np.sign(latest_spread)
    autocorr = float(spread.autocorr(1)) if len(spread) > 3 else np.nan
    duration_hours = (valid["ts"].iloc[-1] - valid["ts"].iloc[0]).total_seconds() / 3600.0
    tier_error = latest_market.get("okx_cross_tier_error")
    target_tier_unsupported = isinstance(tier_error, str) and "exceeds the highest published" in tier_error
    margin_frame = valid.iloc[0:0] if target_tier_unsupported else valid
    out = {
        "symbol": str(valid["symbol"].iloc[-1]),
        "latest_snapshot_utc": str(pd.Timestamp(latest_market["ts"])),
        "snapshots": int(len(valid)),
        "target_notional": finite_or_none(pd.to_numeric(valid.get("target_notional"), errors="coerce").dropna().iloc[-1] if len(pd.to_numeric(valid.get("target_notional"), errors="coerce").dropna()) else np.nan),
        "duration_hours": float(duration_hours),
        "mean_spread_ann": float(spread.mean()),
        "median_spread_ann": float(spread.median()),
        "latest_spread_ann": latest_spread,
        "fresh_spread": bool(fresh_spread),
        "spread_age_hours": float(spread_age_hours),
        "spread_std_ann": float(spread.std()) if len(spread) > 1 else 0.0,
        "sign_same_fraction": float(same_sign.mean()),
        "lag1_autocorr": finite_or_none(autocorr),
        "latest_basis_bps": finite_or_none(latest_market.get("cross_basis_bps")),
        "median3_basis_bps": finite_or_none(basis_series.tail(3).median() if len(basis_series) else np.nan),
        "median6_basis_bps": finite_or_none(basis_series.tail(6).median() if len(basis_series) else np.nan),
        "smooth3_basis_bps": finite_or_none(smooth_basis_latest),
        "smooth3_basis_window_mean_bps": finite_or_none(smooth_mean_latest),
        "smooth3_basis_window_std_bps": finite_or_none(smooth_std_latest),
        "mean_basis_bps": finite_or_none(basis_series.mean() if len(basis_series) else np.nan),
        "basis_std_bps": finite_or_none(basis_series.std() if len(basis_series) else np.nan),
        "basis_lag1_autocorr": finite_or_none(basis_series.autocorr(1) if len(basis_series) > 3 else np.nan),
        "basis_level_reversion_coef": finite_or_none(basis_level_reversion_coef),
        "basis_half_life_steps": finite_or_none(basis_half_life_steps),
        "selected_transient_basis_cost_bps": finite_or_none(transient_basis_cost_bps),
        "positive_entry_cost_bps": finite_or_none(positive_entry_bps),
        "reverse_entry_cost_bps": finite_or_none(reverse_entry_bps),
        "visible_book_complete": bool(visible_book_complete),
        "partial_visible_roundtrip_cost_bps": finite_or_none(partial_visible_roundtrip_bps),
        "selected_roundtrip_cost_bps": finite_or_none(selected_roundtrip_bps),
        "hl_growth_mode": hl_growth_mode,
        "fee_mode": fee_mode,
        "maker_fee_roundtrip_bps": maker_fee_roundtrip_bps,
        "taker_fee_roundtrip_bps": taker_fee_roundtrip_bps,
        "passive_fee_floor_roundtrip_bps": passive_fee_floor_bps,
        "taker_total_roundtrip_cost_bps": finite_or_none(taker_roundtrip_bps),
        "positive_basis_convergence_cost_bps": finite_or_none(positive_basis_convergence_bps),
        "reverse_basis_convergence_cost_bps": finite_or_none(reverse_basis_convergence_bps),
        "selected_convergence_total_cost_bps": finite_or_none(selected_convergence_total_bps),
        "breakeven_days_latest_cost": float(breakeven_days) if np.isfinite(breakeven_days) else None,
        "convergence_breakeven_days_latest_cost": float(convergence_breakeven_days) if np.isfinite(convergence_breakeven_days) else None,
        "direction": direction,
        "okx_cross_mmr": last_valid_numeric(margin_frame, "okx_cross_mmr"),
        "okx_cross_imr": last_valid_numeric(margin_frame, "okx_cross_imr"),
        "okx_cross_max_leverage": last_valid_numeric(margin_frame, "okx_cross_max_leverage"),
        "okx_cross_tier_max_size": last_valid_numeric(margin_frame, "okx_cross_tier_max_size"),
        "okx_cross_tier_error": tier_error if isinstance(tier_error, str) else None,
        "settled_fraction": float((valid["okx_settlement_state"] == "settled").mean()),
    }
    return out


def analyze_crossvenue_snapshots(path: Path, asof: pd.Timestamp | None = None) -> dict:
    frame = load_crossvenue_snapshots(path, before=asof)
    if frame.empty:
        return {"research_only": True, "rows": 0, "symbols": []}
    symbols = [summarize_symbol(group) for _, group in frame.groupby("symbol")]
    latest_targets = {
        row["symbol"]: row.get("target_notional")
        for row in symbols
        if row.get("target_notional") is not None
    }
    unique_targets = sorted(set(latest_targets.values()))
    return {
        "research_only": True,
        "rows": int(len(frame)),
        "target_notional": unique_targets[0] if len(unique_targets) == 1 else None,
        "target_notional_mismatch": latest_targets if len(unique_targets) > 1 else None,
        "start_utc": str(frame["ts"].min()),
        "end_utc": str(frame["ts"].max()),
        "cost_note": "visible roundtrip cost is the sum of visible-book entry and exit impact on both venues when all four target-size fills are complete; taker total cost adds published base-tier OKX plus trade[XYZ] open/close fees. Passive fee floor is maker fees only and excludes adverse selection, queue uncertainty, transfer latency, funding settlement timing, and liquidation reserves; unknown growth-mode state conservatively uses standard HIP-3 fees. The convergence-adjusted column conservatively assumes adverse current basis fully converges",
        "symbols": sorted(symbols, key=lambda row: row.get("breakeven_days_latest_cost") if row.get("breakeven_days_latest_cost") is not None else float("inf")),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is not None and args.out.resolve() == args.path.resolve():
        raise ValueError("--out must not overwrite the immutable snapshot input")
    result = analyze_crossvenue_snapshots(args.path)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
