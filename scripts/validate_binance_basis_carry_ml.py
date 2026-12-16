"""Walk-forward validation of basis-aware Binance same-venue carry selection.

The target is the economically relevant quantity for a long-bStock/short-perp
pair: next settlement funding cash minus the change in perp-over-spot basis.
The script is deliberately causal: a decision at settlement boundary T uses the
hourly candle that completed at T, metrics strictly before T, and only funding
settled at or before T.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_dynamic_allocation import load_full_history_panels
from scripts.validate_binance_samevenue_carry import (
    LEVERAGED_OR_INVERSE_SYMBOLS,
    load_dividend_events,
    merge_dividend_event_maps,
)

SETTLEMENT_HOURS = {0, 8, 16}
EPS = 1e-12

BASELINE_FEATURE_COLUMNS = [
    "basis_level_bp",
    "basis_z30",
    "basis_mom1_bp",
    "basis_mom3_bp",
    "cross_basis_rank",
    "cross_basis_z",
    "lag_funding_bp",
    "funding_mean5_bp",
    "spot_ret1_bp",
    "perp_ret1_bp",
    "log_liquidity",
]

METRIC_FEATURE_COLUMNS = [
    "log_open_interest_value",
    "oi_chg1h",
    "oi_chg8h",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
    "taker_ratio_chg8h",
]

FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS + METRIC_FEATURE_COLUMNS


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def finite_corr(a: pd.Series, b: pd.Series, method: str = "pearson") -> float | None:
    pair = pd.concat([a, b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 5 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return None
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method))


def load_metrics(root: Path, base: str) -> pd.DataFrame:
    path = root / "binance_equity_metrics" / f"{base.lower()}usdt_metrics.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path).copy()
    df["create_time"] = pd.to_datetime(df["create_time"], utc=True).dt.tz_localize(None)
    df = df.sort_values("create_time").drop_duplicates("create_time").set_index("create_time")
    numeric = df.drop(columns=["symbol"], errors="ignore").apply(pd.to_numeric, errors="coerce")
    numeric["log_open_interest_value"] = np.log1p(numeric["sum_open_interest_value"].clip(lower=0.0))
    numeric["oi_chg1h"] = numeric["sum_open_interest_value"] / numeric["sum_open_interest_value"].shift(12) - 1.0
    numeric["oi_chg8h"] = numeric["sum_open_interest_value"] / numeric["sum_open_interest_value"].shift(96) - 1.0
    numeric["taker_ratio_chg8h"] = numeric["sum_taker_long_short_vol_ratio"] - numeric["sum_taker_long_short_vol_ratio"].shift(96)
    return numeric


def load_liquidity(root: Path, base: str) -> pd.DataFrame:
    spot_path = root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv"
    perp_path = root / "binance_equity_futures" / f"{base.lower()}usdt_1h.csv"
    if not spot_path.exists() or not perp_path.exists():
        return pd.DataFrame()
    spot = pd.read_csv(spot_path, usecols=["open_time", "quote_volume"])
    perp = pd.read_csv(perp_path, usecols=["open_time", "quote_volume"])
    daily_path = root / "binance_equity_futures_daily" / f"{base.lower()}usdt_1h.csv"
    if daily_path.exists():
        perp = pd.concat([perp, pd.read_csv(daily_path, usecols=["open_time", "quote_volume"])], ignore_index=True)
        perp = perp.drop_duplicates("open_time", keep="last").sort_values("open_time")
    spot["date"] = pd.to_datetime(pd.to_numeric(spot["open_time"]), unit="ms")
    perp["date"] = pd.to_datetime(pd.to_numeric(perp["open_time"]), unit="ms")
    out = spot.merge(perp, on="date", suffixes=("_spot", "_perp")).set_index("date").sort_index()
    out["liquidity"] = pd.to_numeric(out["quote_volume_spot"], errors="coerce") + pd.to_numeric(out["quote_volume_perp"], errors="coerce")
    return out[["liquidity"]].dropna()


def exact_previous_close_row(panel: pd.DataFrame, boundary: pd.Timestamp) -> pd.Series | None:
    expected = boundary - pd.Timedelta(hours=1)
    try:
        row = panel.loc[expected]
    except KeyError:
        return None
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def causal_timestamp(value) -> pd.Timestamp | None:
    if value in (None, ""):
        return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def event_blackout_mask(boundaries: pd.Series, events: list[dict] | None) -> pd.Series:
    """Exclude dividend windows only when publication evidence predates the decision.

    Yahoo-style dividend rows prove that an event eventually occurred, but not when
    the market could first know it. Untimed rows therefore cannot causally exclude
    candidates; using them would let future notice dates alter historical rankings.
    """
    if not events:
        return pd.Series(False, index=boundaries.index)
    ex_dates = []
    untimed = 0
    for event in events:
        try:
            ex_date = pd.Timestamp(event.get("ex_date")).date()
        except Exception:
            continue
        published = None
        for key in ("source_published_at", "captured_utc", "notice_published_at", "notice_time_utc"):
            published = causal_timestamp(event.get(key))
            if published is not None:
                break
        if published is None:
            untimed += 1
            continue
        ex_dates.append((ex_date, published))
    if not ex_dates:
        return pd.Series(False, index=boundaries.index)
    out = []
    for boundary in boundaries:
        blocked = False
        boundary_naive = causal_timestamp(boundary)
        for ex_date, published in ex_dates:
            ex_midnight = pd.Timestamp(ex_date, tz=boundary.tz)
            if published <= boundary_naive and ex_midnight - pd.Timedelta(hours=24) <= boundary < ex_midnight + pd.Timedelta(hours=8):
                blocked = True
                break
        out.append(blocked)
    return pd.Series(out, index=boundaries.index)


def basis_prices(row: pd.Series, price_mode: str) -> tuple[float, float]:
    if price_mode == "close_close":
        return float(row["spot"]), float(row["perp"])
    if price_mode == "open_open":
        return float(row["spot_open"]), float(row["perp_open"])
    if price_mode == "open_close_mean":
        return (
            (float(row["spot_open"]) + float(row["spot"])) / 2.0,
            (float(row["perp_open"]) + float(row["perp"])) / 2.0,
        )
    raise ValueError(f"unknown price_mode: {price_mode}")


def build_symbol_rows(
    root: Path,
    base: str,
    panel: pd.DataFrame,
    dividend_events: dict[str, list[dict]],
    price_mode: str = "close_close",
) -> pd.DataFrame:
    panel = panel.sort_index()
    boundaries = [ts for ts in panel.index if ts.hour in SETTLEMENT_HOURS]
    rows = []
    metrics = load_metrics(root, base)
    liquidity = load_liquidity(root, base)
    for boundary in boundaries:
        close_row = exact_previous_close_row(panel, boundary)
        if close_row is None:
            continue
        exit_boundary = boundary + pd.Timedelta(hours=8)
        exit_close_row = exact_previous_close_row(panel, exit_boundary)
        try:
            boundary_row = panel.loc[boundary]
        except KeyError:
            continue
        if isinstance(boundary_row, pd.DataFrame):
            boundary_row = boundary_row.iloc[-1]
        spot, perp = basis_prices(close_row, price_mode)
        if min(spot, perp) <= 0.0:
            continue
        basis = (perp / spot - 1.0) * 10_000.0
        exit_basis = dbasis = funding_next = np.nan
        price_carry_bp = funding_cash_bp = np.nan
        if exit_close_row is not None:
            try:
                exit_row = panel.loc[exit_boundary]
                if isinstance(exit_row, pd.DataFrame):
                    exit_row = exit_row.iloc[-1]
                exit_spot, exit_perp = basis_prices(exit_close_row, price_mode)
                if min(exit_spot, exit_perp) > 0.0:
                    exit_basis = (exit_perp / exit_spot - 1.0) * 10_000.0
                    dbasis = exit_basis - basis
                    spot_return = exit_spot / spot - 1.0
                    perp_return = exit_perp / perp - 1.0
                    price_carry_bp = (spot_return - perp_return) * 10_000.0
                    funding_next = exit_row.get("fund_event", np.nan)
                    if np.isfinite(funding_next):
                        funding_cash_bp = float(funding_next) * (exit_perp / perp) * 10_000.0
            except KeyError:
                pass
        funding_lag = boundary_row.get("fund_event", np.nan)
        row = {
            "boundary": boundary,
            "exit_boundary": exit_boundary,
            "symbol": base,
            "basis_level_bp": basis,
            "exit_basis_bp": exit_basis,
            "dbasis8_bp": dbasis,
            "funding_next_bp": float(funding_next) * 10_000.0 if np.isfinite(funding_next) else np.nan,
            "lag_funding_bp": float(funding_lag) * 10_000.0 if np.isfinite(funding_lag) else np.nan,
            "price_carry8_bp": price_carry_bp,
            "funding_cash8_bp": funding_cash_bp,
            "carry8_bp": funding_cash_bp + price_carry_bp if np.isfinite(funding_cash_bp) and np.isfinite(price_carry_bp) else np.nan,
        }
        try:
            row["liquidity"] = float(liquidity.loc[boundary - pd.Timedelta(hours=1), "liquidity"])
        except Exception:
            row["liquidity"] = np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("boundary").drop_duplicates("boundary").set_index("boundary")
    shifted_basis = out["basis_level_bp"].shift(1)
    rolling_mean = shifted_basis.rolling(30, min_periods=10).mean()
    rolling_std = shifted_basis.rolling(30, min_periods=10).std()
    out["basis_z30"] = (out["basis_level_bp"] - rolling_mean) / (rolling_std + EPS)
    out["basis_mom1_bp"] = out["basis_level_bp"] - out["basis_level_bp"].shift(1)
    out["basis_mom3_bp"] = out["basis_level_bp"] - out["basis_level_bp"].shift(3)
    out["funding_mean5_bp"] = out["lag_funding_bp"].shift(1).rolling(5, min_periods=2).mean()
    # Settlement rows are 8h apart; these are 8h returns ending at the boundary.
    # Price returns are reconstructed from basis-neutral inputs only as context.
    # They are not used as standalone directional trading signals.
    # Boundary spot/perp prices are the prior completed candle closes.
    close_spot = pd.Series(index=out.index, dtype=float)
    close_perp = pd.Series(index=out.index, dtype=float)
    close_liq = pd.Series(index=out.index, dtype=float)
    for boundary in out.index:
        close_row = exact_previous_close_row(panel, boundary)
        if close_row is not None:
            close_spot.loc[boundary] = float(close_row["spot"])
            close_perp.loc[boundary] = float(close_row["perp"])
    out["spot_ret1_bp"] = close_spot.pct_change() * 10_000.0
    out["perp_ret1_bp"] = close_perp.pct_change() * 10_000.0
    out["log_liquidity"] = np.log1p(out["liquidity"].clip(lower=0.0))
    out["liquidity_median30"] = out["liquidity"].shift(1).rolling(30, min_periods=10).median()

    if not metrics.empty:
        asof_times = out.index - pd.Timedelta(minutes=10)
        metric_cols = METRIC_FEATURE_COLUMNS
        metric_frame = metrics[metric_cols].copy()
        merged = pd.merge_asof(
            pd.DataFrame({"asof_time": asof_times, "boundary": out.index}),
            metric_frame.reset_index().rename(columns={"create_time": "asof_time"}),
            on="asof_time",
            direction="backward",
            tolerance=pd.Timedelta(minutes=10),
        ).set_index("boundary")
        for col in metric_cols:
            out[col] = merged[col]
    for col in METRIC_FEATURE_COLUMNS:
        if col not in out:
            out[col] = np.nan
    out["dividend_blackout"] = event_blackout_mask(pd.Series(out.index, index=out.index), dividend_events.get(base)).to_numpy()
    return out.reset_index()


def build_basis_carry_features(root: Path, symbols: list[str], panels: dict[str, pd.DataFrame], dividend_events: dict[str, list[dict]], price_mode: str = "close_close") -> pd.DataFrame:
    frames = []
    for base in symbols:
        if base not in panels or base in LEVERAGED_OR_INVERSE_SYMBOLS:
            continue
        frame = build_symbol_rows(root, base, panels[base], dividend_events, price_mode)
        if len(frame):
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    grouped = out.groupby("boundary")["basis_level_bp"]
    out["cross_basis_z"] = (out["basis_level_bp"] - grouped.transform("mean")) / (grouped.transform("std") + EPS)
    out["cross_basis_rank"] = grouped.rank(pct=True) - 0.5
    return out.sort_values(["boundary", "symbol"]).reset_index(drop=True)


def fit_ridge(train: pd.DataFrame, feature_columns: list[str], target: str = "carry8_bp"):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fit = train.dropna(subset=list(feature_columns) + [target]).copy()
    if len(fit) < 100:
        return None, 0
    x = fit[list(feature_columns)].replace([np.inf, -np.inf], np.nan)
    valid = x.notna().all(axis=1)
    fit = fit.loc[valid]
    if len(fit) < 100:
        return None, 0
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2.0, 3.0, 11)))
    model.fit(fit[list(feature_columns)], fit[target])
    return model, len(fit)


def predict_linear_baseline(test: pd.DataFrame) -> pd.Series:
    # Transparent rolling benchmark: expect funding persistence plus partial
    # basis mean reversion. The coefficient is fixed ex ante and deliberately
    # simple so it cannot be tuned on the test rows.
    return test["lag_funding_bp"] + 0.25 * test["basis_z30"]


def evaluate_predictions(features: pd.DataFrame, min_train_rows: int = 1000) -> tuple[pd.DataFrame, dict]:
    rows = []
    boundaries = sorted(features["boundary"].unique())
    for boundary in boundaries:
        train = features[
            (features["boundary"] < boundary)
            & features["carry8_bp"].notna()
            & (~features["dividend_blackout"].fillna(False))
        ]
        test = features[(features["boundary"] == boundary) & (~features["dividend_blackout"].fillna(False))].copy()
        if len(train) < min_train_rows or test.empty:
            continue
        test["pred_z_baseline"] = predict_linear_baseline(test)
        test["pred_funding_only"] = test["lag_funding_bp"]
        for name, cols in [
            ("ridge_base", BASELINE_FEATURE_COLUMNS),
            ("ridge_metrics", FEATURE_COLUMNS),
        ]:
            model, train_rows = fit_ridge(train, cols)
            if model is not None:
                valid = test[list(cols)].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
                if valid.any():
                    test.loc[valid, f"pred_{name}"] = model.predict(test.loc[valid, list(cols)])
        test["train_rows"] = len(train)
        rows.append(test)
    if not rows:
        return pd.DataFrame(), {}
    scored = pd.concat(rows, ignore_index=True)
    metrics = {}
    for col in [c for c in scored.columns if c.startswith("pred_")]:
        metrics[col] = {
            "rows": int(scored[col].notna().sum()),
            "mae_bp": float((scored[col] - scored["carry8_bp"]).abs().mean()),
            "pearson": finite_corr(scored[col], scored["carry8_bp"]),
            "spearman": finite_corr(scored[col], scored["carry8_bp"], "spearman"),
        }
    return scored, metrics


def summarize_time_series(scored: pd.DataFrame, prediction_column: str, top_n: int = 8, min_liquidity: float = 0.0) -> dict:
    per_boundary = []
    selected_counts: dict[str, int] = {}
    for boundary, group in scored.dropna(subset=[prediction_column, "carry8_bp"]).groupby("boundary"):
        if min_liquidity > 0.0:
            group = group[group["liquidity_median30"] >= float(min_liquidity)]
        group = group.sort_values(prediction_column, ascending=False)
        selected = group.head(top_n)
        for symbol in selected["symbol"]:
            selected_counts[str(symbol)] = selected_counts.get(str(symbol), 0) + 1
        per_boundary.append({
            "boundary": boundary,
            "n": int(len(group)),
            "rank_ic": finite_corr(group[prediction_column], group["carry8_bp"], "spearman"),
            "top_mean_carry_bp": float(selected["carry8_bp"].mean()) if len(selected) else None,
            "positive_fraction": float((selected["carry8_bp"] > 0.0).mean()) if len(selected) else None,
        })
    frame = pd.DataFrame(per_boundary)
    if frame.empty:
        return {}
    return {
        "boundaries": int(len(frame)),
        "mean_cross_sectional_rank_ic": float(frame["rank_ic"].mean()),
        "median_cross_sectional_rank_ic": float(frame["rank_ic"].median()),
        "mean_top_carry_before_cost_bp_per_8h": float(frame["top_mean_carry_bp"].mean()),
        "median_top_carry_before_cost_bp_per_8h": float(frame["top_mean_carry_bp"].median()),
        "mean_top_positive_fraction": float(frame["positive_fraction"].mean()),
        "min_liquidity": float(min_liquidity),
        "selected_symbol_frequency": dict(sorted(selected_counts.items(), key=lambda item: item[1], reverse=True)[:20]),
        "net_top_carry_after_cost_bp_per_8h": {
            str(cost): float(frame["top_mean_carry_bp"].mean() - cost)
            for cost in [2.0, 5.0, 14.0, 28.0]
        },
    }


def run_validation(root: Path, universe_path: Path, start: pd.Timestamp, end: pd.Timestamp, data_start: pd.Timestamp, price_mode: str = "close_close") -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    panels = load_full_history_panels(root, symbols, data_start, end)
    dividend_events = merge_dividend_event_maps(
        load_dividend_events(root / "binance_equity_dividend_events_expanded.jsonl"),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    features = build_basis_carry_features(root, symbols, panels, dividend_events, price_mode)
    if features.empty:
        raise RuntimeError("no basis-carry feature rows")
    features = features[(features["boundary"] >= start) & (features["boundary"] < end)].copy()
    scored, prediction_metrics = evaluate_predictions(features)
    scenario_columns = [c for c in scored.columns if c.startswith("pred_")]
    scenarios = {}
    for col in scenario_columns:
        name = col.removeprefix("pred_")
        scenarios[name] = {
            "all": summarize_time_series(scored, col),
            "liquid100k": summarize_time_series(scored, col, min_liquidity=100_000.0),
            "liquid500k": summarize_time_series(scored, col, min_liquidity=500_000.0),
        }
    coverage_by_symbol = scored.groupby("symbol").size().sort_values(ascending=False).to_dict() if len(scored) else {}
    return json_safe({
        "research_only": True,
        "price_mode": price_mode,
        "live_trading_authorized": False,
        "caveat": "hourly candle-close basis is not a synchronized executable quote; apparent mean reversion can be spread/staleness measurement noise. Results exclude leveraged/inverse ETFs and conservative dividend-blackout windows, but still omit synchronized depth, adverse selection, liquidation margin, borrow/financing details, and corporate-action halts.",
        "start": str(start),
        "end": str(end),
        "data_start": str(data_start),
        "feature_rows": int(len(features)),
        "scored_rows": int(len(scored)),
        "symbols": int(features["symbol"].nunique()),
        "coverage_by_symbol": coverage_by_symbol,
        "prediction_metrics": prediction_metrics,
        "scenarios": scenarios,
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--universe", type=Path, default=Path("artifacts/binance_carry_universe.json"))
    parser.add_argument("--start", default="2026-10-01")
    parser.add_argument("--end", default="2026-12-14")
    parser.add_argument("--data-start", default="2026-09-01")
    parser.add_argument("--price-mode", choices=["close_close", "open_open", "open_close_mean"], default="close_close")
    parser.add_argument("--out", type=Path, default=Path("artifacts/research_loop/binance_basis_carry_ml_validation.json"))
    args = parser.parse_args()
    result = run_validation(
        args.artifact_root,
        args.universe,
        pd.Timestamp(args.start),
        pd.Timestamp(args.end),
        pd.Timestamp(args.data_start),
        args.price_mode,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "prediction_metrics": result["prediction_metrics"],
        "scenarios": result["scenarios"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
