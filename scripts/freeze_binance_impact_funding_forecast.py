"""Freeze research-only impact-premium funding forecasts before a settlement."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_impact_premium import (
    DEFAULT_IMN_USD,
    build_impact_premium_observations,
    load_depth_rows,
    load_mark_rows,
)
from scripts.download_binance_premium_index import us_equity_offhours_mask, us_equity_weekend_transition_times

DEFAULT_SYMBOLS = "NVDA,MU,AMD,TSLA,CRCL,SNDK,GOOGL,INTC,MRVL,EWY,SKDD,SKUU,SOXL,SOXS,TQQQ,SQQQ,INTW,MVLL,MUU,SNXX,QQQ,SKHY"
FUNDING_INTERVAL_MS = 8 * 60 * 60 * 1000


def finite_or_none(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return float(value) if np.isfinite(value) else None


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    return value


def window_values(frame: pd.DataFrame, column: str, cutoff_ms: int, window_ms: int) -> pd.Series:
    values = frame.loc[frame["recv_ms"] >= int(cutoff_ms) - int(window_ms), column].dropna()
    return values.astype(float)


def weighted_forecast(stream_rate: float, future_estimate: float | None, elapsed_fraction: float) -> float | None:
    if future_estimate is None or not np.isfinite(float(future_estimate)):
        return None
    return float(elapsed_fraction) * float(stream_rate) + (1.0 - float(elapsed_fraction)) * float(future_estimate)


def funding_scalar_after_deadband(premium: float | None, coefficient: float = 1.0, deadband: float = 0.0005) -> float | None:
    if premium is None or not np.isfinite(float(premium)):
        return None
    adjusted = float(premium) * float(coefficient)
    excess = abs(adjusted) - float(deadband)
    return float(np.sign(adjusted) * excess) if excess > 0.0 else 0.0


def triangular_weighted_mean(times_ms: pd.Series, values: pd.Series, start_ms: int, interval_ms: int) -> float | None:
    pair = pd.concat([times_ms, values], axis=1).dropna()
    if pair.empty:
        return None
    weights = ((pair.iloc[:, 0].astype(float) - float(start_ms)) / float(interval_ms)).clip(lower=0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return None
    return float(np.dot(pair.iloc[:, 1].astype(float), weights) / total)


def offhours_coefficients(times_ms: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(times_ms.astype(np.int64), unit="ms", utc=True)).tz_localize(None)
    offhours = us_equity_offhours_mask(idx).astype(float).to_numpy()
    return pd.Series(1.0 - 0.5 * offhours, index=times_ms.index)


def segment_offhours_coefficient_mean(segment_start_ms: int, segment_end_ms: int, interval_start_ms: int, interval_ms: int) -> float | None:
    """Exactly integrate piecewise-constant session coefficients with triangular time weights.

    Session changes can occur inside a forecast slice. Splitting the slice at those
    transitions avoids assigning a partial first or last minute wholly to either side.
    """
    if segment_end_ms <= segment_start_ms:
        return None
    start_ts = pd.to_datetime(int(segment_start_ms), unit="ms", utc=True)
    end_ts = pd.to_datetime(int(segment_end_ms), unit="ms", utc=True)
    effective_start = pd.Timestamp("2026-12-03 03:30:00", tz="UTC")
    cuts = {int(segment_start_ms), int(segment_end_ms)}
    if int(segment_start_ms) < int(interval_start_ms) < int(segment_end_ms):
        cuts.add(int(interval_start_ms))
    for ts in us_equity_weekend_transition_times(start_ts, end_ts) + [effective_start]:
        ts_ms = int(ts.timestamp() * 1000)
        if int(segment_start_ms) < ts_ms < int(segment_end_ms):
            cuts.add(ts_ms)
    edges_ms = sorted(cuts)

    def triangular_integral(a_ms: int, b_ms: int) -> float:
        # Integral of (t - interval_start) / interval_ms dt, in milliseconds.
        return ((float(b_ms - interval_start_ms) ** 2) - (float(a_ms - interval_start_ms) ** 2)) / (2.0 * float(interval_ms))

    numerator = 0.0
    denominator = 0.0
    duration_numerator = 0.0
    duration_denominator = 0.0
    for a_ms, b_ms in zip(edges_ms[:-1], edges_ms[1:]):
        mid = pd.to_datetime((a_ms + b_ms) / 2.0, unit="ms", utc=True).tz_localize(None)
        coefficient = 0.5 if bool(us_equity_offhours_mask(pd.DatetimeIndex([mid])).iloc[0]) else 1.0
        duration = float(b_ms - a_ms)
        duration_numerator += coefficient * duration
        duration_denominator += duration
        if b_ms <= int(interval_start_ms):
            continue
        weight_integral = triangular_integral(a_ms, b_ms)
        numerator += coefficient * weight_integral
        denominator += weight_integral
    if denominator > 0.0:
        return float(numerator / denominator)
    if duration_denominator > 0.0:
        return float(duration_numerator / duration_denominator)
    return None


def future_offhours_coefficient_mean(cutoff_ms: int, next_funding_ms: int, interval_ms: int) -> float | None:
    if next_funding_ms <= cutoff_ms:
        return None
    return segment_offhours_coefficient_mean(cutoff_ms, next_funding_ms, next_funding_ms - interval_ms, interval_ms)


def summarize_symbol_forecast(frame: pd.DataFrame, symbol: str, cutoff_ms: int, interval_ms: int = FUNDING_INTERVAL_MS) -> dict:
    frame = frame.loc[frame["recv_ms"] <= int(cutoff_ms)].sort_values("recv_ms")
    if frame.empty:
        return {"symbol": symbol, "error": "no causal observations before cutoff"}
    latest = frame.iloc[-1]
    next_funding_ms = int(latest.get("next_funding_ms") or 0)
    if next_funding_ms <= 0:
        return {"symbol": symbol, "error": "missing next funding timestamp"}
    if next_funding_ms <= int(cutoff_ms):
        return {"symbol": symbol, "error": "stale next funding target", "next_funding_ms": next_funding_ms}
    seconds_to_funding = (next_funding_ms - int(cutoff_ms)) / 1000.0
    elapsed_fraction = min(1.0, max(0.0, 1.0 - (next_funding_ms - int(cutoff_ms)) / float(interval_ms)))
    stream_rate = float(latest.get("funding_rate") or 0.0)
    # Binance linearly time-weights premium samples toward the settlement. In the
    # continuous triangular-weight approximation, the first fraction e of the
    # interval therefore carries e^2 of the final settlement weight, not e.
    elapsed_weight_fraction = elapsed_fraction * elapsed_fraction
    windows = {}
    for minutes in (15, 30, 60):
        window_ms = minutes * 60 * 1000
        full = window_values(frame, "instantaneous_funding_after_deadband", cutoff_ms, window_ms)
        offhours = window_values(frame, "instantaneous_funding_offhours", cutoff_ms, window_ms)
        raw_premium = window_values(frame, "premium_index", cutoff_ms, window_ms)
        windows[f"full_{minutes}m_rows"] = int(len(full))
        windows[f"premium_{minutes}m_mean_bps"] = finite_or_none(raw_premium.mean() * 10_000.0) if len(raw_premium) else None
        windows[f"premium_{minutes}m_median_bps"] = finite_or_none(raw_premium.median() * 10_000.0) if len(raw_premium) else None
        windows[f"impact_{minutes}m_mean_bps"] = finite_or_none(full.mean() * 10_000.0) if len(full) else None
        windows[f"impact_{minutes}m_median_bps"] = finite_or_none(full.median() * 10_000.0) if len(full) else None
        windows[f"offhours_{minutes}m_mean_bps"] = finite_or_none(offhours.mean() * 10_000.0) if len(offhours) else None
        windows[f"offhours_{minutes}m_median_bps"] = finite_or_none(offhours.median() * 10_000.0) if len(offhours) else None

    full15 = window_values(frame, "instantaneous_funding_after_deadband", cutoff_ms, 15 * 60 * 1000)
    full30 = window_values(frame, "instantaneous_funding_after_deadband", cutoff_ms, 30 * 60 * 1000)
    off15 = window_values(frame, "instantaneous_funding_offhours", cutoff_ms, 15 * 60 * 1000)
    off30 = window_values(frame, "instantaneous_funding_offhours", cutoff_ms, 30 * 60 * 1000)
    premium15 = window_values(frame, "premium_index", cutoff_ms, 15 * 60 * 1000)
    premium30 = window_values(frame, "premium_index", cutoff_ms, 30 * 60 * 1000)
    settlement_start_ms = next_funding_ms - int(interval_ms)
    interval_frame = frame.loc[frame["recv_ms"] >= settlement_start_ms]
    raw_observed_premium_tw = triangular_weighted_mean(interval_frame["recv_ms"], interval_frame["premium_index"], settlement_start_ms, interval_ms)
    adjusted_interval_premium = interval_frame["premium_index"] * offhours_coefficients(interval_frame["recv_ms"])
    observed_premium_tw = triangular_weighted_mean(interval_frame["recv_ms"], adjusted_interval_premium, settlement_start_ms, interval_ms)
    first_observed_fraction = 1.0
    if len(interval_frame):
        first_observed_fraction = min(1.0, max(0.0, (float(interval_frame["recv_ms"].iloc[0]) - float(settlement_start_ms)) / float(interval_ms)))
    # Only the actually captured segment receives observed-premium weight. Any
    # missing pre-capture segment is assigned to the same future/missing estimate
    # rather than silently treated as if it had the captured mean.
    observed_capture_weight_fraction = max(0.0, elapsed_weight_fraction - first_observed_fraction * first_observed_fraction)
    future_coefficient_mean = future_offhours_coefficient_mean(cutoff_ms, next_funding_ms, interval_ms)
    first_observed_ms = int(interval_frame["recv_ms"].iloc[0]) if len(interval_frame) else int(cutoff_ms)
    missing_coefficient_mean = segment_offhours_coefficient_mean(settlement_start_ms, first_observed_ms, settlement_start_ms, interval_ms)
    missing_capture_weight_fraction = first_observed_fraction * first_observed_fraction
    future_weight_fraction = max(0.0, 1.0 - elapsed_weight_fraction)

    def mechanism_forecast(future_premium: float | None) -> float | None:
        if future_premium is None or observed_premium_tw is None or future_coefficient_mean is None:
            return None
        missing_coefficient = missing_coefficient_mean if missing_coefficient_mean is not None else future_coefficient_mean
        combined_premium = (
            observed_capture_weight_fraction * float(observed_premium_tw)
            + missing_capture_weight_fraction * float(future_premium) * float(missing_coefficient)
            + future_weight_fraction * float(future_premium) * float(future_coefficient_mean)
        )
        return funding_scalar_after_deadband(combined_premium)

    mechanism_15m = mechanism_forecast(float(premium15.mean()) if len(premium15) else None)
    mechanism_30m = mechanism_forecast(float(premium30.median()) if len(premium30) else None)
    offhours_15m = weighted_forecast(stream_rate, float(off15.mean()) if len(off15) else None, elapsed_weight_fraction)
    offhours_30m = weighted_forecast(stream_rate, float(off30.median()) if len(off30) else None, elapsed_weight_fraction)
    ensemble_30m_mean = None
    ensemble_30m_maxabs = None
    if mechanism_30m is not None and offhours_30m is not None:
        ensemble_30m_mean = 0.5 * float(mechanism_30m) + 0.5 * float(offhours_30m)
        ensemble_30m_maxabs = float(mechanism_30m) if abs(float(mechanism_30m)) >= abs(float(offhours_30m)) else float(offhours_30m)
    forecasts_decimal = {
        "stream_persistence": stream_rate,
        "impact_latest": float(latest["instantaneous_funding_after_deadband"]),
        "impact_15m_mean_unweighted": float(full15.mean()) if len(full15) else None,
        "impact_15m_mean_weighted": weighted_forecast(stream_rate, float(full15.mean()) if len(full15) else None, elapsed_weight_fraction),
        "impact_30m_median_weighted": weighted_forecast(stream_rate, float(full30.median()) if len(full30) else None, elapsed_weight_fraction),
        "mechanism_15m_mean_weighted": mechanism_15m,
        "mechanism_30m_median_weighted": mechanism_30m,
        "offhours_15m_mean_weighted": offhours_15m,
        "offhours_30m_median_weighted": offhours_30m,
        "ensemble_30m_mean_weighted": ensemble_30m_mean,
        "ensemble_30m_maxabs_weighted": ensemble_30m_maxabs,
    }
    forecasts = {name: finite_or_none(value * 10_000.0) if value is not None else None for name, value in forecasts_decimal.items()}
    out = {
        "symbol": symbol,
        "latest_observation_utc": str(pd.to_datetime(int(latest["recv_ms"]), unit="ms", utc=True)),
        "next_funding_ms": next_funding_ms,
        "next_funding_utc": str(pd.to_datetime(next_funding_ms, unit="ms", utc=True)),
        "seconds_to_funding": finite_or_none(seconds_to_funding),
        "elapsed_interval_fraction": finite_or_none(elapsed_fraction),
        "elapsed_settlement_weight_fraction": finite_or_none(elapsed_weight_fraction),
        "stream_funding_bps": finite_or_none(stream_rate * 10_000.0),
        "observed_triangular_premium_bps": finite_or_none(observed_premium_tw * 10_000.0) if observed_premium_tw is not None else None,
        "observed_raw_triangular_premium_bps": finite_or_none(raw_observed_premium_tw * 10_000.0) if raw_observed_premium_tw is not None else None,
        "observed_capture_weight_fraction": finite_or_none(observed_capture_weight_fraction),
        "future_weighted_offhours_coefficient": finite_or_none(future_coefficient_mean),
        "missing_capture_weight_fraction": finite_or_none(missing_capture_weight_fraction),
        "missing_weighted_offhours_coefficient": finite_or_none(missing_coefficient_mean),
        "impact_coverage_bid": finite_or_none(latest.get("impact_bid_coverage")),
        "impact_coverage_ask": finite_or_none(latest.get("impact_ask_coverage")),
        "impact_spread_bps": finite_or_none((float(latest["impact_ask"]) / float(latest["impact_bid"]) - 1.0) * 10_000.0) if latest.get("impact_bid") else None,
        "forecasts_bps": forecasts,
    }
    out.update(windows)
    return out



def load_latest_imn_map(path: Path, symbols: set[str], cutoff_ms: int | None = None) -> tuple[dict[str, float], str | None]:
    if not path.exists():
        raise FileNotFoundError(f"leverage snapshot artifact is required but missing: {path}")
    latest = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") != "binance_leverage_bracket_snapshot_v0_1":
                continue
            captured_ms = int(row.get("captured_ms") or 0)
            if cutoff_ms is not None and captured_ms > int(cutoff_ms):
                continue
            if latest is None or captured_ms >= int(latest.get("captured_ms") or 0):
                latest = row
    if latest is None:
        return {}, None
    out = {}
    for symbol in symbols:
        item = (latest.get("symbols") or {}).get(symbol + "USDT") or (latest.get("symbols") or {}).get(symbol)
        if item and item.get("imn_usd"):
            out[symbol] = float(item["imn_usd"])
    return out, str(latest.get("sha256"))

def freeze_forecasts(
    depth_paths: list[Path],
    mark_paths: list[Path],
    symbols: list[str],
    cutoff_ms: int,
    imn_usd: float = DEFAULT_IMN_USD,
    tolerance_ms: int = 1_500,
    leverage_snapshot_path: Path | None = None,
) -> dict:
    symbol_set = {symbol.upper().removesuffix("USDT") for symbol in symbols}
    depth = load_depth_rows(depth_paths, symbol_set)
    marks = load_mark_rows(mark_paths, symbol_set)
    depth = depth.loc[depth["recv_ms"] <= int(cutoff_ms)].copy() if not depth.empty else depth
    marks = marks.loc[marks["recv_ms"] <= int(cutoff_ms)].copy() if not marks.empty else marks
    imn_map = {}
    imn_source_sha256 = None
    if leverage_snapshot_path is not None:
        imn_map, imn_source_sha256 = load_latest_imn_map(leverage_snapshot_path, symbol_set, cutoff_ms=cutoff_ms)
    effective_imn = {symbol: float(imn_map.get(symbol, imn_usd)) for symbol in symbol_set} if leverage_snapshot_path is not None else imn_usd
    observations = build_impact_premium_observations(depth, marks, symbol_set, imn_usd=effective_imn, tolerance_ms=tolerance_ms) if not depth.empty and not marks.empty else {}
    return {
        "event_type": "binance_impact_funding_forecast_freeze",
        "research_only": True,
        "cutoff_ms": int(cutoff_ms),
        "cutoff_utc": str(pd.to_datetime(int(cutoff_ms), unit="ms", utc=True)),
        "imn_usd": float(imn_usd),
        "imn_usd_by_symbol": effective_imn if isinstance(effective_imn, dict) else {},
        "imn_snapshot_usd_by_symbol": imn_map,
        "imn_fallback_usd": float(imn_usd),
        "imn_source_sha256": imn_source_sha256,
        "forecast_interval_ms": FUNDING_INTERVAL_MS,
        "forecast_note": "weighted forecasts assume future instantaneous premium equals the frozen recent-window estimate; mechanism forecasts coefficient-adjust off-hours samples, weight only the actually captured interval segment as observed, impute missing and future segments with coefficient-adjusted forms of that estimate, and apply the funding deadband once, while legacy impact forecasts average after-deadband values diagnostically; they are not validated alpha",
        "causality_note": "depth and mark rows after cutoff_ms are excluded before alignment, so no later-arriving mark can enter the freeze",
        "symbols": {
            symbol: summarize_symbol_forecast(frame, symbol, cutoff_ms)
            for symbol, frame in sorted(observations.items())
        },
    }


def append_immutable(path: Path, row: dict) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if int(existing.get("cutoff_ms") or 0) == int(row["cutoff_ms"]):
                    return False
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(row), allow_nan=False, separators=(",", ":")) + "\n")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--mark-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS)
    parser.add_argument("--cutoff-ms", type=int, default=None)
    parser.add_argument("--imn-usd", type=float, default=DEFAULT_IMN_USD)
    parser.add_argument("--tolerance-ms", type=int, default=1_500)
    parser.add_argument("--leverage-snapshot", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_leverage_bracket_snapshots.jsonl"))
    parser.add_argument("--no-leverage-snapshot", action="store_true", help="use --imn-usd as a fixed notional instead of reading leverage snapshots")
    parser.add_argument("--state-out", type=Path, required=True)
    args = parser.parse_args()
    cutoff_ms = int(args.cutoff_ms if args.cutoff_ms is not None else time.time() * 1000.0)
    symbols = [part.strip().upper() for part in args.symbols.split(",") if part.strip()]
    leverage_snapshot = None if args.no_leverage_snapshot else args.leverage_snapshot
    row = freeze_forecasts(args.depth_paths, args.mark_paths, symbols, cutoff_ms, imn_usd=args.imn_usd, tolerance_ms=args.tolerance_ms, leverage_snapshot_path=leverage_snapshot)
    appended = append_immutable(args.state_out, row)
    row["appended_to_state"] = appended
    print(json.dumps(json_safe(row), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
