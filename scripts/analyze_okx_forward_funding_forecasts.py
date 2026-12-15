"""Compare ex ante OKX funding forecasts with later realized settlements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def numeric(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out if np.isfinite(out) else np.nan


def finite_or_none(value) -> float | None:
    out = numeric(value)
    return float(out) if np.isfinite(out) else None


def as_unix_ms(value) -> int:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.timestamp() * 1000.0)


def load_forward_metrics(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    snapshot = json.loads(line)
                    snapshot_ms = as_unix_ms(snapshot["ts"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                for asset in snapshot.get("assets", []):
                    try:
                        funding_time_ms = int(asset.get("funding_time") or 0)
                    except (TypeError, ValueError):
                        continue
                    if funding_time_ms <= 0:
                        continue
                    rows.append({
                        "symbol": asset.get("symbol"),
                        "snapshot_ms": snapshot_ms,
                        "predicted": numeric(asset.get("next_funding_rate")),
                        "funding_time_ms": funding_time_ms,
                        "prev_funding_time_ms": int(asset.get("prev_funding_time") or 0) if str(asset.get("prev_funding_time") or "0").isdigit() else 0,
                        "next_funding_time_ms": int(asset.get("next_funding_time") or 0) if str(asset.get("next_funding_time") or "0").isdigit() else 0,
                        "settled": numeric(asset.get("settled_funding_rate")),
                        "settlement_state": asset.get("settlement_state"),
                    })
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.loc[frame["symbol"].notna()].sort_values(["symbol", "snapshot_ms"]).reset_index(drop=True)
    return frame


def extract_forecast_settlement_events(frame: pd.DataFrame, max_forecast_age_hours: float = 2.0) -> pd.DataFrame:
    """Pair the last pre-settlement forecast with the first post-transition settled rate.

    A settlement is recognized only after `funding_time` advances beyond the
    target boundary and the public endpoint reports `settled`; this prevents a
    still-processing row from reusing the previous settlement as the target.
    """
    events = []
    if frame.empty:
        return pd.DataFrame()
    max_age_ms = int(float(max_forecast_age_hours) * 3600.0 * 1000.0)
    for symbol, group in frame.groupby("symbol"):
        group = group.sort_values("snapshot_ms")
        unique_times = sorted(int(value) for value in group["funding_time_ms"].unique())
        positive_gaps = [right - left for left, right in zip(unique_times, unique_times[1:]) if right > left]
        # OKX perpetual funding intervals are normally hourly/four-hourly/eight-hourly.
        # A larger observed gap is evidence of missing recorder coverage, not a valid interval.
        inferred_interval_ms = min((gap for gap in positive_gaps if gap <= 8 * 3600 * 1000), default=None)
        for funding_time_ms, pre_group in group.groupby("funding_time_ms"):
            funding_time_ms = int(funding_time_ms)
            pre = pre_group.loc[
                (pre_group["snapshot_ms"] < funding_time_ms)
                & pre_group["predicted"].notna()
            ]
            if pre.empty:
                continue
            last_pre = pre.iloc[-1]
            explicit_next = int(last_pre.get("next_funding_time_ms") or 0)
            funding_interval_ms = explicit_next - funding_time_ms if explicit_next > funding_time_ms else inferred_interval_ms
            forecast_age_ms = funding_time_ms - int(last_pre["snapshot_ms"])
            if funding_interval_ms is None or funding_interval_ms <= 0:
                continue
            if forecast_age_ms < 0 or forecast_age_ms > max_age_ms:
                continue
            expected_next_time = funding_time_ms + funding_interval_ms if funding_interval_ms is not None else None
            post = group.loc[
                (group["snapshot_ms"] > funding_time_ms)
                & (group["funding_time_ms"] > funding_time_ms)
                & (group["settlement_state"] == "settled")
                & group["settled"].notna()
            ]
            if expected_next_time is not None:
                post = post.loc[post["funding_time_ms"] == expected_next_time]
            if post.empty:
                continue
            first_post = post.iloc[0]
            predicted = numeric(last_pre["predicted"])
            realized = numeric(first_post["settled"])
            prior = numeric(last_pre["settled"])
            if not np.isfinite(predicted) or not np.isfinite(realized):
                continue
            events.append({
                "symbol": symbol,
                "funding_time_ms": funding_time_ms,
                "forecast_snapshot_ms": int(last_pre["snapshot_ms"]),
                "settlement_snapshot_ms": int(first_post["snapshot_ms"]),
                "forecast_age_hours": forecast_age_ms / 3600.0 / 1000.0,
                "predicted": predicted,
                "realized": realized,
                "prior_settled": prior,
                "error": realized - predicted,
                "prior_error": realized - prior if np.isfinite(prior) else np.nan,
                "funding_interval_hours": funding_interval_ms / 3600.0 / 1000.0 if funding_interval_ms is not None else None,
            })
    return pd.DataFrame(events).sort_values(["funding_time_ms", "symbol"]).reset_index(drop=True) if events else pd.DataFrame()


def summarize_events(events: pd.DataFrame) -> dict:
    if events.empty:
        return {"events": 0, "symbols": 0}
    out = {
        "events": int(len(events)),
        "symbols": int(events["symbol"].nunique()),
        "start_utc": str(pd.to_datetime(int(events["funding_time_ms"].min()), unit="ms", utc=True)),
        "end_utc": str(pd.to_datetime(int(events["funding_time_ms"].max()), unit="ms", utc=True)),
        "mean_forecast_age_hours": finite_or_none(events["forecast_age_hours"].mean()),
    }
    for prefix, column in [("forecast", "error"), ("prior_settlement", "prior_error")]:
        err = events[column].dropna() * 10_000.0
        out[f"{prefix}_mae_bps"] = finite_or_none(err.abs().mean())
        out[f"{prefix}_rmse_bps"] = finite_or_none(np.sqrt((err ** 2).mean()))
        out[f"{prefix}_median_abs_error_bps"] = finite_or_none(err.abs().median())
        out[f"{prefix}_p90_abs_error_bps"] = finite_or_none(err.abs().quantile(0.9))
    valid = events.loc[events["predicted"].notna() & events["realized"].notna()]
    nonzero = valid.loc[(valid["predicted"] != 0.0) | (valid["realized"] != 0.0)]
    prior_valid = valid.loc[valid["prior_settled"].notna()]
    out["pearson_correlation"] = finite_or_none(valid["predicted"].corr(valid["realized"], method="pearson"))
    out["spearman_correlation"] = finite_or_none(valid["predicted"].corr(valid["realized"], method="spearman"))
    out["prior_pearson_correlation"] = finite_or_none(prior_valid["prior_settled"].corr(prior_valid["realized"], method="pearson"))
    out["prior_spearman_correlation"] = finite_or_none(prior_valid["prior_settled"].corr(prior_valid["realized"], method="spearman"))
    out["sign_accuracy_nonzero"] = finite_or_none((np.sign(nonzero["predicted"]) == np.sign(nonzero["realized"])).mean()) if len(nonzero) else None
    out["mean_realized_when_predicted_positive_bps"] = finite_or_none(valid.loc[valid["predicted"] > 0.0, "realized"].mean() * 10_000.0)
    out["mean_realized_when_predicted_negative_bps"] = finite_or_none(valid.loc[valid["predicted"] < 0.0, "realized"].mean() * 10_000.0)
    signed_carry = np.sign(valid["predicted"]) * valid["realized"] * 10_000.0
    out["mean_signed_carry_per_event_bps"] = finite_or_none(signed_carry.mean())
    out["median_signed_carry_per_event_bps"] = finite_or_none(signed_carry.median())
    out["positive_signed_carry_fraction"] = finite_or_none((signed_carry > 0.0).mean())
    prior_carry = np.sign(prior_valid["prior_settled"]) * prior_valid["realized"] * 10_000.0
    out["prior_mean_signed_carry_per_event_bps"] = finite_or_none(prior_carry.mean())
    rows = []
    for symbol, group in events.groupby("symbol"):
        err = group["error"].dropna() * 10_000.0
        rows.append({
            "symbol": symbol,
            "events": int(len(group)),
            "mae_bps": finite_or_none(err.abs().mean()),
            "p90_abs_error_bps": finite_or_none(err.abs().quantile(0.9)),
            "mean_predicted_bps": finite_or_none(group["predicted"].mean() * 10_000.0),
            "mean_realized_bps": finite_or_none(group["realized"].mean() * 10_000.0),
        })
    out["per_symbol"] = sorted(rows, key=lambda row: row["mae_bps"] if row["mae_bps"] is not None else -1.0, reverse=True)
    return out


def analyze_forward_funding_forecasts(paths: list[Path], max_forecast_age_hours: float = 2.0) -> dict:
    frame = load_forward_metrics(paths)
    events = extract_forecast_settlement_events(frame, max_forecast_age_hours)
    return {
        "research_only": True,
        "method": "last strictly pre-boundary public OKX funding forecast versus first post-transition settled rate; measures causal forecast slippage, not executable alpha",
        "snapshot_rows": int(len(frame)),
        "events": int(len(events)),
        "summary": summarize_events(events),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--max-forecast-age-hours", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = analyze_forward_funding_forecasts(args.paths, args.max_forecast_age_hours)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
