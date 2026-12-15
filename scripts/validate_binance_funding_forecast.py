"""Walk-forward cross-sectional validation of causal equity-perp funding forecasts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.download_binance_premium_index import us_equity_offhours_mask
from scripts.validate_binance_samevenue_carry import load_pair, load_split_events

BASE_FEATURE_COLUMNS = [
    "fund7", "fund14", "fund28", "fundsd14", "fundpos14",
    "mom7", "mom14", "vol7", "vol14", "basis14", "basissd14",
    "medvol14", "age", "marketfund14",
]
MECHANISM_FEATURE_COLUMNS = [
    "prem7", "prem14", "prem28", "premend", "premw8", "premewma8", "premewma24",
    "premadj7", "premadj14", "premadjw8", "premofffrac7",
    "premsd14", "prempos14", "premclip14", "premavail",
]
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + MECHANISM_FEATURE_COLUMNS


def spot_volume_frame(root: Path, base: str) -> pd.DataFrame:
    path = root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv"
    df = pd.read_csv(path, usecols=["open_time", "quote_volume"])
    df["date"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit="ms")
    df["quote_volume"] = pd.to_numeric(df["quote_volume"], errors="coerce")
    return df[["date", "quote_volume"]].dropna()


def aggregate_minute_premium_to_hourly(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["minute_date"] = pd.to_datetime(df["date"])
    for col in ["close", "count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Preserve true minute ordering before collapsing to the hour label. Sorting
    # only after rounding would make same-hour order depend on input ordering.
    df = df.dropna(subset=["minute_date", "close"]).sort_values("minute_date")
    df["date"] = df["minute_date"].dt.floor("h")
    return df.groupby("date", as_index=False).agg({"close": "last", "count": "sum"})


def monthly_premium_frame(root: Path, base: str) -> pd.DataFrame:
    """Hourly premium panel, backfilled by monthly archives and extended by daily minutes."""
    frames = []
    monthly_path = root / "binance_premium_index_monthly" / f"{base.lower()}usdt_premium_1h.parquet"
    if monthly_path.exists():
        monthly = pd.read_parquet(monthly_path)
        monthly["date"] = pd.to_datetime(monthly["date"])
        for col in ["close", "count"]:
            monthly[col] = pd.to_numeric(monthly[col], errors="coerce")
        frames.append(monthly[["date", "close", "count"]].dropna())
    daily_path = root / "binance_premium_index" / f"{base.lower()}usdt_premium_1m.parquet"
    if daily_path.exists():
        minute = pd.read_parquet(daily_path)
        frames.append(aggregate_minute_premium_to_hourly(minute))
    if not frames:
        raise RuntimeError(f"no premium-index history for {base}")
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("date", keep="last").sort_values("date")


def premium_feature_values(premium: pd.DataFrame | None, feature_end: pd.Timestamp) -> dict[str, float]:
    """Causal mechanism features from hourly premium-index candles.

    Premium is dimensionless per funding interval in Binance's formula. Multiply
    means by 3*365 only to put eight-hour-equivalent values on an approximate
    annual scale; ridge standardization makes the constant economically irrelevant
    but keeps diagnostics interpretable.
    """
    keys = ["prem7", "prem14", "prem28", "premend", "premw8", "premewma8", "premewma24", "premadj7", "premadj14", "premadjw8", "premofffrac7", "premsd14", "prempos14", "premclip14", "premavail"]
    if premium is None or not len(premium):
        return {key: 0.0 for key in keys}
    hist = premium[premium["date"] < feature_end]
    if not len(hist):
        return {key: 0.0 for key in keys}
    # A candle opened in the prior hour is complete at an exact hourly boundary.
    # Anything older means the archive is stale; short-term premium signals must
    # not remain frozen at old values and silently masquerade as current ones.
    if feature_end - pd.Timestamp(hist["date"].max()) > pd.Timedelta(hours=1, minutes=1):
        return {key: np.nan for key in keys}

    def window(days: int) -> pd.Series:
        return hist[hist["date"] >= feature_end - pd.Timedelta(days=days)]["close"].dropna()

    p7 = window(7)
    p14 = window(14)
    p28 = window(28)
    last8 = hist.tail(8)["close"].dropna()
    if len(last8):
        weights = np.arange(1, len(last8) + 1, dtype=float)
        weighted8 = float(np.dot(last8.to_numpy(dtype=float), weights) / weights.sum())
    else:
        weighted8 = np.nan
    close_all = hist["close"].dropna()
    ewma8 = float(close_all.tail(8).ewm(span=4, adjust=False).mean().iloc[-1]) if len(close_all) else np.nan
    ewma24 = float(close_all.tail(24).ewm(span=12, adjust=False).mean().iloc[-1]) if len(close_all) else np.nan
    # Binance's December 2026 TradFi notice halves each raw premium sample while
    # the underlying market is in Orderbook-EWMA off-hours mode. The public
    # premium series is therefore transformed here for mechanism features rather
    # than assuming the pre-change funding mapping still applies.
    offhours = us_equity_offhours_mask(pd.DatetimeIndex(hist["date"])).to_numpy(dtype=bool)
    adjusted_close = pd.Series(hist["close"].to_numpy(dtype=float) * np.where(offhours, 0.5, 1.0), index=hist["date"])
    adj7 = adjusted_close[adjusted_close.index >= feature_end - pd.Timedelta(days=7)]
    adj14 = adjusted_close[adjusted_close.index >= feature_end - pd.Timedelta(days=14)]
    adjlast8 = adjusted_close.tail(8)
    if len(adjlast8):
        aw = np.arange(1, len(adjlast8) + 1, dtype=float)
        adjw8 = float(np.dot(adjlast8.to_numpy(dtype=float), aw) / aw.sum())
    else:
        adjw8 = np.nan
    off7 = offhours[hist["date"] >= feature_end - pd.Timedelta(days=7)]
    count14 = hist[hist["date"] >= feature_end - pd.Timedelta(days=14)]["count"].dropna()
    hour_coverage = min(1.0, len(p14) / float(14 * 24))
    sample_coverage = min(1.0, float(count14.mean()) / 720.0) if len(count14) else 0.0
    return {
        "prem7": float(p7.mean() * 1095.0) if len(p7) else 0.0,
        "prem14": float(p14.mean() * 1095.0) if len(p14) else 0.0,
        "prem28": float(p28.mean() * 1095.0) if len(p28) else 0.0,
        "premend": float(hist["close"].iloc[-1] * 1095.0),
        "premw8": float(weighted8 * 1095.0) if np.isfinite(weighted8) else 0.0,
        "premewma8": float(ewma8 * 1095.0) if np.isfinite(ewma8) else 0.0,
        "premewma24": float(ewma24 * 1095.0) if np.isfinite(ewma24) else 0.0,
        "premadj7": float(adj7.mean() * 1095.0) if len(adj7) else 0.0,
        "premadj14": float(adj14.mean() * 1095.0) if len(adj14) else 0.0,
        "premadjw8": float(adjw8 * 1095.0) if np.isfinite(adjw8) else 0.0,
        "premofffrac7": float(np.mean(off7)) if len(off7) else 0.0,
        "premsd14": float(p14.std() * 1095.0) if len(p14) > 1 else 0.0,
        "prempos14": float((p14 > 0.0).mean()) if len(p14) else 0.0,
        "premclip14": float((p14.abs() >= 0.0005).mean()) if len(p14) else 0.0,
        "premavail": float(hour_coverage * sample_coverage),
    }


def funding_cadence_hours(panel: pd.DataFrame, end: pd.Timestamp, default: float = 8.0) -> float:
    if "fund_event" not in panel:
        return float(default)
    events = panel.index[(panel.index < end) & panel["fund_event"].notna()]
    diffs = pd.Series(events).diff().dropna()
    if not len(diffs):
        return float(default)
    cadence = diffs.median().total_seconds() / 3600.0
    return float(cadence) if cadence > 0 else float(default)


def funding_coverage_is_current(panel: pd.DataFrame, feature_end: pd.Timestamp, window: pd.Series) -> bool:
    """Whether observed settlement events cover a trailing funding window.

    `fund` is zero in most hours because funding is event-based. When event
    metadata is available, use its cadence to distinguish those legitimate
    zeros from an archive that stopped inside the window.
    """
    if "fund_event" not in panel:
        return True
    events = panel.index[(panel.index < feature_end) & panel["fund_event"].notna()]
    if len(events) < 2:
        return False
    cadence_hours = funding_cadence_hours(panel, feature_end)
    if cadence_hours <= 0:
        return False
    if feature_end - events.max() > pd.Timedelta(hours=cadence_hours) + pd.Timedelta(minutes=1):
        return False
    in_window = events[events >= window.index.min()] if len(window) else events[:0]
    expected = max(1.0, len(window) / cadence_hours)
    return len(in_window) >= 0.95 * expected


def build_weekly_funding_features(
    panels: dict[str, pd.DataFrame],
    volume_frames: dict[str, pd.DataFrame],
    boundaries: list[pd.Timestamp],
    premium_frames: dict[str, pd.DataFrame] | None = None,
    *,
    forward_days: int = 7,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build strictly causal weekly features and next-week mean funding targets.

    All trailing features use rows with timestamp `< boundary`; the target uses
    rows `>= boundary` and `< boundary + forward_days`. Candle timestamps are
    bar-open times, so this convention does not consume the boundary candle.
    """
    rows = []
    forward_delta = pd.Timedelta(days=forward_days)
    for boundary in boundaries:
        boundary = pd.Timestamp(boundary)
        # Hourly candles are indexed by open time but their close is unknowable
        # until the hour completes. For an intrahour cutoff, end trailing data at
        # the prior hour and start outcomes at the next hour, skipping the
        # cutoff-straddling candle entirely.
        feature_end = boundary.floor("h")
        target_start = boundary.ceil("h")
        market_values = []
        trailing_maps = {}
        for base, panel in panels.items():
            trailing = panel[(panel.index < feature_end) & (panel.index >= feature_end - pd.Timedelta(days=14))]["fund"]
            trailing_maps[base] = trailing
            if len(trailing) >= int(14 * 24 * 0.74) and funding_coverage_is_current(panel, feature_end, trailing):
                market_values.append(float(trailing.mean() * 8760.0))
        market_mean = float(np.mean(market_values)) if market_values else np.nan
        for base, panel in panels.items():
            if len(panel) < 100:
                continue
            future = panel[(panel.index >= target_start) & (panel.index < target_start + forward_delta)]["fund"]
            f7 = panel[(panel.index < feature_end) & (panel.index >= feature_end - pd.Timedelta(days=7))]["fund"]
            f14 = trailing_maps.get(base, pd.Series(dtype=float))
            f28 = panel[(panel.index < feature_end) & (panel.index >= feature_end - pd.Timedelta(days=28))]["fund"]
            if len(f14) < int(14 * 24 * 0.74):
                continue
            if not funding_coverage_is_current(panel, feature_end, f14):
                continue
            if "fund_event" in panel:
                cadence_hours = funding_cadence_hours(panel, feature_end)
                future_events = panel[
                    (panel.index >= target_start) & (panel.index < target_start + forward_delta) & panel["fund_event"].notna()
                ]
                target_observed = include_target and len(future_events) > 0
                expected_events = max(1.0, float(forward_days * 24) / cadence_hours)
                target_coverage = min(1.0, len(future_events) / expected_events)
            else:
                target_observed = include_target and len(future) > 0
                target_coverage = len(future) / float(forward_days * 24)
            hist = panel[panel.index < feature_end]
            if len(hist) < 8 * 24:
                continue
            returns = hist["perp"].pct_change()

            def momentum(days: int) -> float:
                window = hist[hist.index >= feature_end - pd.Timedelta(days=days)]["perp"]
                if len(window) < int(days * 12):
                    return np.nan
                return float(window.iloc[-1] / window.iloc[0] - 1.0)

            def volatility(days: int) -> float:
                window = returns[returns.index >= feature_end - pd.Timedelta(days=days)]
                if len(window) < int(days * 12):
                    return np.nan
                return float(window.std() * np.sqrt(8760.0))

            basis = hist["perp"] / hist["spot"] - 1.0
            basis14 = basis[basis.index >= feature_end - pd.Timedelta(days=14)]
            volume = volume_frames.get(base)
            if volume is not None and len(volume):
                vol_window = volume[(volume["date"] < feature_end) & (volume["date"] >= feature_end - pd.Timedelta(days=14))]["quote_volume"]
                median_volume = float(vol_window.median() / 1000.0) if len(vol_window) else np.nan
            else:
                median_volume = np.nan
            premium = premium_frames.get(base) if premium_frames is not None else None
            premium_features = premium_feature_values(premium, feature_end)
            rows.append({
                "boundary": boundary,
                "symbol": base,
                **premium_features,
                # Funding is sparse event cashflow on an hourly grid. Normalize
                # by the full target week, not by however many candles happen to
                # be archived; otherwise a partial week inflates the annual rate.
                "target": float(future.sum() / float(forward_days * 24) * 8760.0) if target_observed else np.nan,
                "target_coverage": float(target_coverage),
                "fund7": float(f7.mean() * 8760.0),
                "fund14": float(f14.mean() * 8760.0),
                "fund28": float(f28.mean() * 8760.0) if len(f28) else np.nan,
                "fundsd14": float(f14.std() * 8760.0),
                "fundpos14": float((f14 > 0.0).mean()),
                "mom7": momentum(7),
                "mom14": momentum(14),
                "vol7": volatility(7),
                "vol14": volatility(14),
                "basis14": float(basis14.mean()) if len(basis14) else np.nan,
                "basissd14": float(basis14.std()) if len(basis14) else np.nan,
                "medvol14": float(np.log1p(median_volume)) if np.isfinite(median_volume) else np.nan,
                "age": float((feature_end - panel.index.min()).days),
                "marketfund14": market_mean,
            })
    columns = ["boundary", "symbol", "target", "target_coverage"] + FEATURE_COLUMNS
    out = pd.DataFrame(rows, columns=columns).replace([np.inf, -np.inf], np.nan)
    # Missing targets must not remove a symbol retroactively: at the decision
    # boundary it was still eligible. Training/evaluation handles those targets
    # explicitly instead of letting future coverage alter the ranked universe.
    return out.dropna(subset=FEATURE_COLUMNS)


def walkforward_ridge_forecast(
    data: pd.DataFrame,
    feature_columns: list[str] | None = None,
    *,
    min_train_weeks: int = 6,
    top_n: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Expanding-window ridge forecast; each test week uses only earlier weeks."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feature_columns = list(FEATURE_COLUMNS if feature_columns is None else feature_columns)
    rows = []
    if not len(data) or "boundary" not in data.columns:
        return pd.DataFrame(rows), {}
    for boundary in sorted(data["boundary"].unique()):
        coverage = data["target_coverage"] if "target_coverage" in data else pd.Series(1.0, index=data.index)
        train = data[(data["boundary"] < boundary) & data["target"].notna() & (coverage >= 0.60)]
        test = data[data["boundary"] == boundary]
        if train["boundary"].nunique() < int(min_train_weeks) or not len(train) or len(test) < 15:
            continue
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3.0, 3.0, 13)))
        model.fit(train[feature_columns], train["target"])
        prediction = model.predict(test[feature_columns])
        baseline = test["fund14"].to_numpy(dtype=float)
        # Zero-fill only rows with no observed outcome at all. Partially observed
        # funding weeks keep their observed settlement mean instead of having real
        # gains or losses erased. Rows remain selectable regardless of outcome
        # coverage, so future data availability cannot change the portfolio pick.
        target = test["target"].fillna(0.0).to_numpy(dtype=float)

        def rank_ic(values: np.ndarray) -> float:
            return float(pd.Series(values).corr(pd.Series(target), method="spearman"))

        test_with_prediction = test.assign(prediction=prediction)
        rows.append({
            "boundary": pd.Timestamp(boundary).isoformat(),
            "symbols": int(len(test)),
            "missing_target_symbols": int(test["target"].isna().sum()),
            "mean_target_coverage": float(test["target_coverage"].mean()) if "target_coverage" in test else 1.0,
            "rank_ic_model": rank_ic(prediction),
            "rank_ic_trailing14": rank_ic(baseline),
            "top5_future_funding_model": float(test_with_prediction.assign(target_eval=target).nlargest(int(top_n), "prediction")["target_eval"].mean()),
            "top5_future_funding_trailing14": float(test.assign(target_eval=target).nlargest(int(top_n), "fund14")["target_eval"].mean()),
            "mae_model": float(np.mean(np.abs(prediction - target))),
            "mae_trailing14": float(np.mean(np.abs(baseline - target))),
        })
    weekly = pd.DataFrame(rows)
    if not len(weekly):
        return weekly, {}
    diff_ic = (weekly["rank_ic_model"] - weekly["rank_ic_trailing14"]).dropna()
    diff_top = (weekly["top5_future_funding_model"] - weekly["top5_future_funding_trailing14"]).dropna()
    summary = {
        "weeks": int(len(weekly)),
        "mean_rank_ic_model": float(weekly["rank_ic_model"].mean()),
        "mean_rank_ic_trailing14": float(weekly["rank_ic_trailing14"].mean()),
        "mean_rank_ic_improvement": float(diff_ic.mean()),
        "rank_ic_improvement_t_naive": float(diff_ic.mean() / (diff_ic.std() / np.sqrt(len(diff_ic)))) if len(diff_ic) > 1 and diff_ic.std() > 0 else 0.0,
        "mean_top5_future_funding_model": float(weekly["top5_future_funding_model"].mean()),
        "mean_top5_future_funding_trailing14": float(weekly["top5_future_funding_trailing14"].mean()),
        "top5_improvement_t_naive": float(diff_top.mean() / (diff_top.std() / np.sqrt(len(diff_top)))) if len(diff_top) > 1 and diff_top.std() > 0 else 0.0,
        "mean_mae_model": float(weekly["mae_model"].mean()),
        "mean_mae_trailing14": float(weekly["mae_trailing14"].mean()),
        "caveat": "small expanding weekly sample; naive t statistics ignore serial correlation, model-selection bias, execution cost, financing, and multiple comparisons",
    }
    return weekly, summary


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def load_panels(root: Path, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    panels = {}
    for base in symbols:
        try:
            panel, _ = load_pair(root, base, split_events)
            panel = panel[(panel.index >= start) & (panel.index < end)]
            # End-of-sample coverage must not decide historical universe
            # membership. Causal trailing-history requirements inside feature
            # construction determine when a listing first becomes eligible.
            if len(panel) >= 1:
                panels[base] = panel
        except Exception:
            continue
    return panels


def run_validation(root: Path, universe_path: Path, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    panels = load_panels(root, symbols, start, end)
    boundaries = list(pd.date_range(start + pd.Timedelta(days=30), end - pd.Timedelta(days=8), freq="7D"))
    volume_frames = {}
    for base in panels:
        try:
            volume_frames[base] = spot_volume_frame(root, base)
        except Exception:
            pass
    premium_frames = {}
    for base in panels:
        try:
            premium_frames[base] = monthly_premium_frame(root, base)
        except Exception:
            pass
    features = build_weekly_funding_features(panels, volume_frames, boundaries, premium_frames)
    weekly, summary = walkforward_ridge_forecast(features, FEATURE_COLUMNS)
    base_weekly, base_summary = walkforward_ridge_forecast(features, BASE_FEATURE_COLUMNS)
    return json_safe({
        "start": str(start),
        "end": str(end),
        "panel_count": len(panels),
        "feature_rows": int(len(features)),
        "feature_columns": FEATURE_COLUMNS,
        "weekly": weekly.to_dict("records"),
        "summary": summary,
        "base_model_weekly": base_weekly.to_dict("records"),
        "base_model_summary": base_summary,
        "mechanism_increment": {
            "rank_ic": summary.get("mean_rank_ic_model", np.nan) - base_summary.get("mean_rank_ic_model", np.nan) if summary and base_summary else np.nan,
            "top5_future_funding": summary.get("mean_top5_future_funding_model", np.nan) - base_summary.get("mean_top5_future_funding_model", np.nan) if summary and base_summary else np.nan,
        },
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--out", default="artifacts/research_loop/binance_funding_forecast_validation.json")
    args = ap.parse_args()
    result = run_validation(
        Path(args.artifact_root), Path(args.universe), pd.Timestamp(args.start), pd.Timestamp(args.end)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
