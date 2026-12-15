"""Cross-venue basis-shock and liquidation-buffer diagnostics for the paper basket."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.binance_hl_carry_paper import BINANCE_HL_UNIVERSE, load_decisions
from scripts.validate_binance_funding_forecast import json_safe


def load_basis_panel(cache: Path, base: str) -> pd.Series:
    coin = BINANCE_HL_UNIVERSE[base]
    safe = coin.lower().replace(":", "_")
    spot = pd.read_csv(cache / "binance" / f"{base.lower()}_binance_1h.csv")
    spot["date"] = pd.to_datetime(pd.to_numeric(spot["open_time"]), unit="ms")
    spot = spot.set_index("date")
    perp = pd.read_csv(cache / "hl_candles" / f"{safe}_1h.csv")
    perp["date"] = pd.to_datetime(pd.to_numeric(perp["t"]), unit="ms")
    perp = perp.set_index("date")
    pair = spot[["close"]].join(perp[["c"]], how="inner").dropna()
    if pair.empty:
        raise ValueError(f"no overlapping spot/perp candles for {base}")
    return np.log(pair["close"] / pair["c"])




def load_margin_panel(cache: Path, base: str) -> pd.DataFrame:
    """Load hourly Hyperliquid close/funding rows for isolated-margin stress replay."""
    coin = BINANCE_HL_UNIVERSE[base]
    safe = coin.lower().replace(":", "_")
    perp = pd.read_csv(cache / "hl_candles" / f"{safe}_1h.csv")
    perp["date"] = pd.to_datetime(pd.to_numeric(perp["t"]), unit="ms") + pd.Timedelta(hours=1)
    close = perp.set_index("date")["c"].astype(float).sort_index()
    observed_times = set(close.index)
    index = pd.date_range(close.index.min(), close.index.max(), freq="h")
    close = close.reindex(index).ffill()
    funding = pd.read_csv(cache / "hl_funding" / f"{safe}_funding.csv", usecols=["time", "funding_rate"])
    funding["time"] = pd.to_datetime(funding["time"]).dt.floor("h")
    rates = funding.groupby("time")["funding_rate"].last().reindex(index)
    return pd.DataFrame({
        "close": close,
        "funding_rate": rates.fillna(0.0).astype(float),
        "funding_observed": rates.notna().astype(int),
        "price_observed": index.isin(observed_times).astype(int),
    }, index=index)


def simulate_isolated_short_margin(
    panel: pd.DataFrame,
    *,
    leverage: float,
    max_leverage: float,
    taker_fee_bps: float = 4.5,
    liquidation_exempt_time: pd.Timestamp | None = None,
) -> dict:
    """Stress-replay one isolated short perp margin account per unit initial notional.

    Positive funding is credited to the short at exact settlement timestamps.
    There is no automatic top-up from the off-venue spot leg. Maintenance margin
    is approximated as half the initial margin rate at maximum leverage, and the
    hourly close is used as a mark/oracle proxy. Missing post-entry settlements
    censor the verdict instead of being treated as zero funding. Once liquidation
    is triggered, the position stops accruing funding or later price recovery.
    """
    if len(panel) < 1:
        return {}
    leverage = float(leverage)
    max_leverage = float(max_leverage)
    if leverage < 1.0 or max_leverage < leverage:
        raise ValueError("invalid leverage configuration")

    funding_missing = panel["funding_observed"].astype(int) == 0 if "funding_observed" in panel else pd.Series(False, index=panel.index)
    funding_missing = funding_missing.copy()
    funding_missing.iloc[0] = False
    price_missing = panel["price_observed"].astype(int) == 0 if "price_observed" in panel else pd.Series(False, index=panel.index)
    price_missing = price_missing.copy()
    if len(price_missing) and bool(price_missing.iloc[0]):
        raise ValueError("entry boundary has no observed close price")
    price_missing.iloc[0] = False
    missing = funding_missing | price_missing
    coverage_censored = bool(missing.any())
    measurement_panel = panel
    coverage_censor_time = None
    funding_censor_time = pd.Timestamp(funding_missing[funding_missing].index[0]) if bool(funding_missing.any()) else None
    price_censor_time = pd.Timestamp(price_missing[price_missing].index[0]) if bool(price_missing.any()) else None
    if coverage_censored:
        coverage_censor_time = pd.Timestamp(missing[missing].index[0])
        measurement_panel = panel[panel.index < coverage_censor_time]
        if not len(measurement_panel):
            measurement_panel = panel.iloc[:1]

    execution_prices = measurement_panel["execution_price"] if "execution_price" in measurement_panel else measurement_panel["close"]
    funding_prices = measurement_panel["funding_price"] if "funding_price" in measurement_panel else measurement_panel["close"]
    p0 = float(execution_prices.iloc[0])
    if p0 <= 0.0:
        raise ValueError("nonpositive entry price")
    quantity = 1.0 / p0
    initial_margin = 1.0 / leverage
    entry_fee = float(taker_fee_bps) / 10_000.0
    maintenance_rate = 0.5 / max_leverage

    funding_payment = quantity * funding_prices * measurement_panel["funding_rate"]
    funding_payment = funding_payment.copy()
    funding_payment.iloc[0] = 0.0
    cumulative_funding = funding_payment.cumsum()
    unrealized = quantity * (p0 - measurement_panel["close"])
    equity = initial_margin - entry_fee + unrealized + cumulative_funding
    maintenance = maintenance_rate * quantity * measurement_panel["close"]
    margin_ratio = equity / maintenance
    liquidation_evaluable = pd.Series(True, index=margin_ratio.index)
    if liquidation_exempt_time is not None and pd.Timestamp(liquidation_exempt_time) in liquidation_evaluable.index:
        liquidation_evaluable.loc[pd.Timestamp(liquidation_exempt_time)] = False
    liquidated_mask = (margin_ratio <= 1.0) & liquidation_evaluable
    liquidated_before_censor = bool(liquidated_mask.any())
    liquidation_time = margin_ratio[liquidated_mask].index[0] if liquidated_before_censor else None

    if liquidation_time is not None:
        measurement_panel = measurement_panel.loc[:liquidation_time]
        funding_payment = funding_payment.loc[measurement_panel.index]
        cumulative_funding = cumulative_funding.loc[measurement_panel.index]
        unrealized = unrealized.loc[measurement_panel.index]
        equity = equity.loc[measurement_panel.index]
        maintenance = maintenance.loc[measurement_panel.index]
        margin_ratio = margin_ratio.loc[measurement_panel.index]
        liquidation_evaluable = liquidation_evaluable.loc[measurement_panel.index]

    liquidated = True if liquidated_before_censor else (None if coverage_censored else False)
    liquidation_price = float(measurement_panel["close"].iloc[-1]) if liquidated_before_censor else None
    last = measurement_panel.iloc[-1]
    return {
        "leverage": leverage,
        "max_leverage": max_leverage,
        "initial_margin_per_notional": initial_margin,
        "maintenance_margin_rate": maintenance_rate,
        "entry_fee_per_notional": entry_fee,
        "entry_time": measurement_panel.index[0],
        "end_time": measurement_panel.index[-1],
        "sample_end_time": panel.index[-1],
        "entry_price": p0,
        "end_price": float(last["close"]),
        "max_adverse_price_move_fraction": float(measurement_panel["close"].max() / p0 - 1.0),
        "min_margin_ratio": float(margin_ratio[liquidation_evaluable].min()) if bool(liquidation_evaluable.any()) else None,
        "liquidated": liquidated,
        "coverage_censored": coverage_censored,
        "funding_censor_time": funding_censor_time,
        "price_censor_time": price_censor_time,
        "liquidation_time": liquidation_time,
        "liquidation_price": liquidation_price,
        "liquidation_price_move_fraction": float(liquidation_price / p0 - 1.0) if liquidated_before_censor else None,
        "funding_cash_per_notional": float(cumulative_funding.iloc[-1]),
        "unrealized_pnl_per_notional": float(unrealized.iloc[-1]),
        "equity_end_per_notional": float(equity.iloc[-1]),
        "maintenance_end_per_notional": float(maintenance.iloc[-1]),
        "mark_snapshot_hours": int((panel["mark_snapshot_used"] == 1).sum()) if "mark_snapshot_used" in panel else 0,
        "mean_mark_snapshot_lag_seconds": float(pd.to_numeric(panel["snapshot_lag_seconds"], errors="coerce").mean()) if "snapshot_lag_seconds" in panel else None,
        "missing_funding_hours": int((panel["funding_observed"] == 0).sum()) if "funding_observed" in panel else 0,
        "missing_price_hours": int((panel["price_observed"] == 0).sum()) if "price_observed" in panel else 0,
        "bars": int(len(measurement_panel)),
        "sample_bars": int(len(panel)),
    }


def elapsed_basis_changes(basis: pd.Series, hours: int) -> pd.Series:
    """Log-basis changes only between observations separated by exactly `hours`."""
    values = {}
    changes = []
    for ts, value in basis.items():
        previous_ts = pd.Timestamp(ts) - pd.Timedelta(hours=int(hours))
        if previous_ts in values:
            changes.append(float(value) - float(values[previous_ts]))
        values[pd.Timestamp(ts)] = float(value)
    return pd.Series(changes, dtype=float)


def worst_risk_ratio(rows: list[dict]) -> float | None:
    ratios = [
        float(row["historical_max_24h_over_isolated_buffer"])
        for row in rows
        if row.get("historical_max_24h_over_isolated_buffer") is not None
        and np.isfinite(float(row["historical_max_24h_over_isolated_buffer"]))
    ]
    return max(ratios) if ratios else None


def margin_risk_rows(decisions: list[dict], cache: Path) -> list[dict]:
    if not decisions:
        return []
    latest = sorted(decisions, key=lambda x: pd.Timestamp(x["decision_boundary"]))[-1]
    rows = []
    for base, weight in sorted((latest.get("weights") or {}).items()):
        if not weight:
            continue
        meta = (latest.get("funding_forecasts") or {}).get(base) or {}
        try:
            raw_leverage = meta.get("max_leverage")
            if raw_leverage in (None, ""):
                raise ValueError("missing leverage metadata")
            max_leverage = float(raw_leverage)
            if not np.isfinite(max_leverage) or max_leverage < 1.0:
                raise ValueError("invalid leverage metadata")
            initial_margin_rate = 1.0 / max_leverage
            maintenance_margin_rate = initial_margin_rate / 2.0
            isolated_buffer = initial_margin_rate - maintenance_margin_rate
            basis = load_basis_panel(cache, base)
            adverse_1h = -elapsed_basis_changes(basis, 1).dropna()
            adverse_24h = -elapsed_basis_changes(basis, 24).dropna()
            if adverse_1h.empty or adverse_24h.empty:
                raise ValueError("insufficient contiguous elapsed-hour basis observations")
            row = {
                "symbol": base,
                "weight": float(weight),
                "max_leverage": max_leverage,
                "only_isolated": meta.get("only_isolated"),
                "margin_mode": meta.get("margin_mode"),
                "initial_margin_rate": initial_margin_rate,
                "estimated_maintenance_margin_rate": maintenance_margin_rate,
                "isolated_liquidation_buffer_fraction": isolated_buffer,
                "basis_observations": int(len(basis)),
                "basis_last_fraction": float(np.exp(basis.iloc[-1]) - 1.0),
                "max_adverse_basis_move_1h": float(adverse_1h.max()),
                "p99_adverse_basis_move_1h": float(adverse_1h.quantile(0.99)),
                "max_adverse_basis_move_24h": float(adverse_24h.max()),
                "p99_adverse_basis_move_24h": float(adverse_24h.quantile(0.99)),
                "historical_max_24h_over_isolated_buffer": float(adverse_24h.max() / isolated_buffer) if isolated_buffer > 0 else None,
                "leverage_scenarios": {
                    str(int(leverage)): {
                        "initial_margin_rate": 1.0 / float(leverage),
                        "liquidation_buffer_fraction": 1.0 / float(leverage) - maintenance_margin_rate,
                        "max24h_adverse_over_buffer": float(adverse_24h.max() / (1.0 / float(leverage) - maintenance_margin_rate)),
                    }
                    for leverage in sorted({int(max_leverage), 10, 5, 3, 2})
                    if leverage <= max_leverage and (1.0 / float(leverage) - maintenance_margin_rate) > 0.0
                },
            }
            try:
                margin_panel = load_margin_panel(cache, base)
                row["liquidation_simulations"] = {
                    str(int(leverage)): simulate_isolated_short_margin(
                        margin_panel,
                        leverage=float(leverage),
                        max_leverage=max_leverage,
                    )
                    for leverage in sorted({int(max_leverage), 10, 5, 3, 2})
                    if leverage <= max_leverage
                }
            except Exception as exc:
                row["liquidation_simulation_error"] = str(exc)
        except Exception as exc:
            row = {"symbol": base, "weight": float(weight), "error": str(exc)}
        rows.append(row)
    return rows


def liquidation_summary(rows: list[dict]) -> dict:
    """Aggregate isolated-short liquidation stress results by leverage scenario."""
    out = {}
    for row in rows:
        for leverage, result in (row.get("liquidation_simulations") or {}).items():
            bucket = out.setdefault(leverage, {"liquidated_symbols": [], "censored_symbols": [], "min_margin_ratio": None, "symbols": []})
            bucket["symbols"].append(row.get("symbol"))
            ratio = result.get("min_margin_ratio")
            if ratio is not None and np.isfinite(float(ratio)):
                bucket["min_margin_ratio"] = (
                    float(ratio)
                    if bucket["min_margin_ratio"] is None
                    else min(float(bucket["min_margin_ratio"]), float(ratio))
                )
            if result.get("liquidated") is None:
                bucket["censored_symbols"].append(row.get("symbol"))
                continue
            if result.get("liquidated"):
                bucket["liquidated_symbols"].append(row.get("symbol"))
    for bucket in out.values():
        bucket["liquidated_count"] = len(bucket["liquidated_symbols"])
        bucket["censored_count"] = len(bucket["censored_symbols"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default="artifacts/binance_hl_carry_paper/binance_hl_carry_decisions.jsonl")
    ap.add_argument("--cache", default="artifacts/binance_hl_carry_paper/cache")
    ap.add_argument("--out", default="artifacts/research_loop/binance_hl_margin_risk.json")
    args = ap.parse_args()
    rows = margin_risk_rows(load_decisions(Path(args.decisions)), Path(args.cache))
    worst = worst_risk_ratio(rows)
    result = json_safe({
        "caveat": "short-sample isolated-margin stress simulator using hourly closes as mark/oracle proxies and maintenance margin approximated as half maximum-leverage initial margin; includes exact archived funding cash and entry taker fee but excludes margin tiers, oracle discontinuities, corporate-action halts/rebasing, liquidation penalties/recovery, auto-deleveraging, cross-margin offsets, transfer latency, and automatic top-up from off-venue bStock collateral",
        "rows": rows,
        "worst_historical_max24h_over_isolated_buffer": worst,
        "liquidation_summary": liquidation_summary(rows),
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
