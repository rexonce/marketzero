"""Stress-test Binance same-venue bStock/perp carry under portfolio-margin mechanics.

The module is intentionally scenario-based rather than a claim of exact exchange
accounting. It combines three first-order effects that a simple spot-minus-perp
backtest misses: bStock collateral haircuts, futures maintenance margin, and the
negative-USDT-balance interest created when the short-perp leg loses cash while
the economically offsetting gain is locked inside the bStock collateral asset.
Standalone symbol diagnostics intentionally do not assume cross-position cash
offsets; portfolio-level interest must be aggregated separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_samevenue_carry import (
    LEVERAGED_OR_INVERSE_SYMBOLS,
    SYMBOLS,
    fixed_quantity_step_returns,
    load_panels,
    trim_panel_to_funding_coverage,
)

COLLATERAL_RULES_OBSERVED_DATE = "2026-12-15"

# Ordinary Portfolio-Margin collateral ratios observed on Binance's public
# collateral-ratio trading-rules page on that date. These are venue-controlled
# point-in-time parameters, not immutable contract constants.
ORDINARY_PM_COLLATERAL_RATES = {
    "AMD": 0.50, "INTC": 0.50, "LITE": 0.50, "MRVL": 0.50, "TSLA": 0.50,
    "CRCL": 0.60, "GOOGL": 0.60, "MSTR": 0.60, "MU": 0.60, "NVDA": 0.60,
    "SKHY": 0.60, "SNDK": 0.60, "SPCX": 0.60, "QQQ": 0.70,
}

# First-tier PM Pro caps in USD from the public tiered-collateral table. Inside
# the first tier the collateral rate is 100%; larger balances are tiered down.
PMPRO_FIRST_TIER_CAP_USD = {
    "QQQ": 800_000.0, "SPCX": 800_000.0, "NVDA": 800_000.0, "CRCL": 800_000.0,
    "SNDK": 800_000.0, "MU": 800_000.0, "MSTR": 800_000.0, "GOOGL": 800_000.0,
    "SKHY": 800_000.0, "TSLA": 200_000.0, "INTC": 200_000.0, "AMD": 200_000.0,
    "LITE": 200_000.0, "MRVL": 200_000.0,
}


DEFAULT_SCENARIOS = {
    # Filled per symbol from the observed public collateral table. Exact
    # maintenance tiers vary by symbol/notional; the middle 5% case is a
    # conservative small-position TradFi tier, not a quote.
    "ordinary_pm_asset_collateral": {"collateral_rate": None, "mmr": 0.05},
    # PM Pro notices show a 100% first tier for several bStocks up to a cap.
    # This is an eligibility-dependent upside case, not the default assumption.
    "pmpro_first_tier_100_collateral": {"collateral_rate": 1.00, "mmr": 0.05},
    # Collateral ratios can be changed by the venue. This stress approximates a
    # sudden haircut plus a higher maintenance tier without claiming exact rules.
    "stressed_40_collateral_10_mmr": {"collateral_rate": 0.40, "mmr": 0.10},
}


def scenarios_for_symbol(symbol: str) -> dict:
    scenarios = {k: dict(v) for k, v in DEFAULT_SCENARIOS.items()}
    scenarios["ordinary_pm_asset_collateral"]["collateral_rate"] = ORDINARY_PM_COLLATERAL_RATES.get(
        symbol, 0.50
    )
    return scenarios


def json_float_or_none(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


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
        return float(value) if np.isfinite(float(value)) else None
    return value


def basis_diagnostics(panel: pd.DataFrame) -> dict:
    basis = panel["perp"] / panel["spot"] - 1.0
    out = {
        "mean_bps": float(basis.mean() * 10_000.0),
        "std_bps": float(basis.std() * 10_000.0),
        "end_bps": float(basis.iloc[-1] * 10_000.0),
        "max_rise_from_prior_low_bps": float((basis - basis.cummin()).max() * 10_000.0),
    }
    for hours in [1, 8, 24]:
        prior = pd.Series(basis.to_numpy(), index=basis.index + pd.Timedelta(hours=hours)).reindex(basis.index)
        diff = (basis - prior).dropna() * 10_000.0
        out[f"adverse_{hours}h_p99_bps"] = float(diff.quantile(0.99)) if len(diff) else float("nan")
        out[f"adverse_{hours}h_max_bps"] = float(diff.max()) if len(diff) else float("nan")
    return out


def negative_balance_diagnostics(
    steps: pd.DataFrame,
    annual_interest_rate: float = 0.035,
    cash_buffer: float = 0.0,
    negative_threshold: float = 0.0,
) -> tuple[pd.Series, dict]:
    """Approximate daily Portfolio-Margin negative-USDT-balance interest.

    Positive funding and positive short-perp PnL increase USDT cash; adverse
    short-perp PnL decreases it. Interest is charged only on the portion of a
    negative balance above the venue/VIP threshold at 00:00 UTC.
    Accrued interest itself increases the negative balance for later midnight
    assessments. Exact collateral-index composition and intraday transfer/repay
    behavior are still outside this scenario diagnostic.
    """
    spot0 = float(steps["spot"].iloc[0])
    perp0 = float(steps["perp"].iloc[0])
    unit_ratio = perp0 / spot0
    perp_close_ret = steps["perp"] / perp0 - 1.0
    # Candle rows are indexed by open time but their close is not knowable until
    # the end of that hour. The 00:00 balance assessment can use the prior
    # candle close plus the funding settlement at the 00:00 boundary; it cannot
    # use price movement inside the candle that starts at midnight.
    perp_start_ret = perp_close_ret.shift(1).fillna(0.0)
    if "perp_open" in steps:
        # Hourly archives cannot observe the exact 00:00 mark: the prior close is
        # stale across any gap, while the current open is the first trade after
        # the boundary. For a short-perp stress test, use the higher of those
        # boundary candidates. This deliberately chooses the conservative cash
        # stress rather than pretending either tick is exact exchange accounting.
        open_ret = steps["perp_open"] / perp0 - 1.0
        perp_start_ret.iloc[1:] = np.maximum(perp_start_ret.iloc[1:], open_ret.iloc[1:])
    funding_cash = steps["funding_ret"].cumsum()
    # fixed_quantity_step_returns hedges equal underlying units, so when the
    # entry perp price differs from spot the initial perp notional is
    # unit_ratio times the initial spot notional. Cash losses and margin must
    # use that same exposure rather than an inverse-perp-price quantity.
    base_cash = cash_buffer + funding_cash - unit_ratio * perp_start_ret
    midnight = steps.index.hour == 0
    interest = pd.Series(0.0, index=steps.index)
    chargeable = pd.Series(0.0, index=steps.index)
    cumulative_interest = 0.0
    midnight_positions = np.flatnonzero(midnight)
    for pos in midnight_positions:
        cash_now = float(base_cash.iloc[pos]) - cumulative_interest
        chargeable_now = max(-cash_now - float(negative_threshold), 0.0)
        chargeable.iloc[pos] = chargeable_now
        if chargeable_now > 0.0:
            charge = chargeable_now * float(annual_interest_rate) / 365.0
            interest.iloc[pos] = charge
            cumulative_interest += charge
    detail = {
        "annual_interest_rate": float(annual_interest_rate),
        "cash_buffer_fraction": float(cash_buffer),
        "negative_threshold_fraction": float(negative_threshold),
        "mean_chargeable_negative_balance": float(chargeable.loc[midnight].mean()),
        "max_chargeable_negative_balance": float(chargeable.loc[midnight].max()),
        "negative_midnight_fraction": float((chargeable.loc[midnight] > 0.0).mean()),
        "interest_drag_total": float(interest.sum()),
        "interest_drag_annualized": 0.0,
        "interest_drag_total_at_20pct_rate_stress": float(interest.sum() * 0.20 / max(float(annual_interest_rate), 1e-12)),
    }
    if len(steps.index) > 1:
        days = max((steps.index[-1] - steps.index[0]).total_seconds() / 86_400.0, 1e-9)
        detail["interest_drag_annualized"] = float(interest.sum() * 365.0 / days)
        detail["interest_drag_annualized_at_20pct_rate_stress"] = float(
            detail["interest_drag_annualized"] * 0.20 / max(float(annual_interest_rate), 1e-12)
        )
    return interest, detail


def upward_liquidation_return(
    collateral_rate: float,
    mmr: float,
    cash_buffer: float = 0.0,
    unit_ratio: float = 1.0,
) -> float:
    """Approximate fixed-quantity upward price move at which adjusted equity meets maintenance.

    One unit of initial spot notional controls `unit_ratio` units of initial
    perpetual notional. A simultaneous upward return r changes haircut collateral
    by collateral_rate*(1+r), short-perp cash by -unit_ratio*r, and maintenance
    approximately as mmr*unit_ratio*(1+r). Positive funding, fees, interest,
    basis divergence, open-order loss, and collateral-index caps are excluded, so
    this is a simplified boundary diagnostic rather than an exact exchange
    liquidation price.
    """
    u = float(unit_ratio)
    numerator = float(cash_buffer) + float(collateral_rate) - float(mmr) * u
    denominator = u + float(mmr) * u - float(collateral_rate)
    return numerator / denominator if denominator > 0.0 else float("inf")


def portfolio_margin_path(
    steps: pd.DataFrame,
    collateral_rate: float,
    mmr: float,
    cash_buffer: float = 0.0,
    interest: pd.Series | None = None,
    collateral_index_discount: float = 0.0,
) -> pd.DataFrame:
    """Approximate unified-account equity and maintenance per initial pair notional."""
    out = pd.DataFrame(index=steps.index)
    spot0 = float(steps["spot"].iloc[0])
    perp0 = float(steps["perp"].iloc[0])
    unit_ratio = perp0 / spot0
    spot_ratio = steps["spot"] / spot0
    perp_ratio = steps["perp"] / perp0
    funding_cash = steps["funding_ret"].cumsum()
    interest_cash = interest.cumsum() if interest is not None else 0.0
    futures_cash = funding_cash - unit_ratio * (perp_ratio - 1.0) - interest_cash
    collateral_value = (
        float(collateral_rate)
        * spot_ratio
        * (1.0 - float(collateral_index_discount))
    )
    out["adjusted_equity"] = float(cash_buffer) + collateral_value + futures_cash
    out["maintenance_margin"] = float(mmr) * unit_ratio * perp_ratio
    out["unimmr"] = out["adjusted_equity"] / out["maintenance_margin"].replace(0.0, np.nan)
    out["spot_ratio"] = spot_ratio
    out["perp_ratio"] = perp_ratio
    out["futures_cash"] = futures_cash
    return out


def rolling_window_stress(
    panel: pd.DataFrame,
    window_days: int = 30,
    step_days: int = 3,
    cash_buffers: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20),
    collateral_rate: float = 0.60,
) -> dict:
    """Scan rolling windows for adverse short-perp cash and unified-margin stress."""
    if 0.0 not in {float(x) for x in cash_buffers}:
        raise ValueError("cash_buffers must include 0.0 for the baseline margin path")
    rows = []
    buffer_rows: dict[float, list[dict]] = {float(x): [] for x in cash_buffers}
    if len(panel) < 24 * 20:
        return {"window_days": window_days, "step_days": step_days, "n_windows": 0}
    spec = {"collateral_rate": float(collateral_rate), "mmr": 0.05}
    for start in panel.index[::24 * step_days]:
        end = start + pd.Timedelta(days=window_days)
        window = panel[(panel.index >= start) & (panel.index < end)]
        if len(window) < 24 * 20:
            continue
        steps = fixed_quantity_step_returns(window)
        window_result = {
            "perp_window_return": float(window["perp"].iloc[-1] / window["perp"].iloc[0] - 1.0),
        }
        zero_interest = None
        zero_detail = None
        for buffer in cash_buffers:
            interest, detail = negative_balance_diagnostics(
                steps, annual_interest_rate=0.035, cash_buffer=float(buffer)
            )
            buffer_rows[float(buffer)].append(detail)
            if float(buffer) == 0.0:
                zero_interest = interest
                zero_detail = detail
        path = portfolio_margin_path(
            steps,
            collateral_rate=spec["collateral_rate"],
            mmr=spec["mmr"],
            interest=zero_interest,
        )
        window_result.update({
            "interest_drag_annualized": zero_detail["interest_drag_annualized"],
            "mean_chargeable_negative_balance": zero_detail["mean_chargeable_negative_balance"],
            "max_chargeable_negative_balance": zero_detail["max_chargeable_negative_balance"],
            "min_unimmr": float(path["unimmr"].min()),
        })
        rows.append(window_result)
    if not rows:
        return {"window_days": window_days, "step_days": step_days, "n_windows": 0}
    sensitivity = {}
    for buffer, items in buffer_rows.items():
        if not items:
            continue
        worst = max(x["interest_drag_annualized"] for x in items)
        sensitivity[str(buffer)] = {
            "mean_interest_drag_annualized": float(np.mean([x["interest_drag_annualized"] for x in items])),
            "worst_interest_drag_annualized": float(worst),
            "worst_interest_drag_annualized_at_20pct_rate_stress": float(worst * 0.20 / 0.035),
            "worst_mean_negative_balance": float(max(x["mean_chargeable_negative_balance"] for x in items)),
        }
    return {
        "window_days": window_days,
        "step_days": step_days,
        "n_windows": len(rows),
        "mean_interest_drag_annualized": float(np.mean([x["interest_drag_annualized"] for x in rows])),
        "worst_interest_drag_annualized": float(max(x["interest_drag_annualized"] for x in rows)),
        "worst_interest_drag_annualized_at_20pct_rate_stress": float(max(x["interest_drag_annualized"] for x in rows) * 0.20 / 0.035),
        "worst_mean_negative_balance": float(max(x["mean_chargeable_negative_balance"] for x in rows)),
        "worst_max_negative_balance": float(max(x["max_chargeable_negative_balance"] for x in rows)),
        "worst_min_unimmr": float(min(x["min_unimmr"] for x in rows)),
        "max_perp_window_return": float(max(x["perp_window_return"] for x in rows)),
        "cash_buffer_sensitivity": sensitivity,
    }


def evaluate_symbol(
    panel: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    annual_interest_rate: float,
    cash_buffer: float,
    negative_threshold: float,
    scenarios: dict[str, dict] | None = None,
    symbol: str = "",
) -> dict:
    full_panel = panel.copy()
    panel = panel[panel.index >= start].copy()
    if end is not None:
        panel = panel[panel.index < end]
    if len(panel) < 25:
        return {}
    steps = fixed_quantity_step_returns(panel)
    interest, interest_detail = negative_balance_diagnostics(
        steps,
        annual_interest_rate=annual_interest_rate,
        cash_buffer=cash_buffer,
        negative_threshold=negative_threshold,
    )
    effective_scenarios = scenarios or scenarios_for_symbol(symbol)
    margin = {}
    for name, spec in effective_scenarios.items():
        path = portfolio_margin_path(
            steps,
            collateral_rate=float(spec["collateral_rate"]),
            mmr=float(spec["mmr"]),
            cash_buffer=cash_buffer,
            interest=interest,
        )
        margin[name] = {
            "collateral_rate": float(spec["collateral_rate"]),
            "mmr": float(spec["mmr"]),
            "min_unimmr": float(path["unimmr"].min()),
            "end_unimmr": float(path["unimmr"].iloc[-1]),
            "breach_105_count": int((path["unimmr"] < 1.05).sum()),
            "min_adjusted_equity": float(path["adjusted_equity"].min()),
            "approx_upward_liquidation_return": json_float_or_none(upward_liquidation_return(
                spec["collateral_rate"],
                spec["mmr"],
                cash_buffer=cash_buffer,
                unit_ratio=float(panel["perp"].iloc[0]) / float(panel["spot"].iloc[0]),
            )),
        }
    return {
        "basis": basis_diagnostics(panel),
        "negative_balance": interest_detail,
        "portfolio_margin": margin,
        "rolling_30d_stress": rolling_window_stress(full_panel, collateral_rate=ORDINARY_PM_COLLATERAL_RATES.get(symbol, 0.50)),
    }


def run_validation(root: Path, symbols: list[str] | None = None) -> dict:
    symbols = symbols or [x for x in SYMBOLS if x not in LEVERAGED_OR_INVERSE_SYMBOLS]
    panels, _common, funding_map = load_panels(root, symbols, include_funding=True)
    panels = {
        symbol: trim_panel_to_funding_coverage(panel, funding_map[symbol])
        for symbol, panel in panels.items()
    }
    start = pd.Timestamp("2026-10-16")
    rows = {}
    for symbol in symbols:
        if symbol not in panels:
            continue
        rows[symbol] = evaluate_symbol(
            panels[symbol],
            start=start,
            end=None,
            annual_interest_rate=0.035,
            cash_buffer=0.0,
            negative_threshold=0.0,
            symbol=symbol,
        )
    valid = {k: v for k, v in rows.items() if v}
    return {
        "holdout_start": str(start),
        "assumptions": {
            "annual_negative_balance_interest_rate": 0.035,
            "cash_buffer_fraction": 0.0,
            "negative_threshold_fraction": 0.0,
            "notional": "one unit of initial spot notional with an equal-unit perpetual short",
        },
        "caveat": (
            "Scenario diagnostic, not exact Binance accounting. Collateral index composition, "
            "tiered notional brackets, open-order loss, collateral-rate changes, negative-balance "
            "thresholds by VIP, corporate-action pauses, execution liquidity, "
            "and forced reduction/liquidation sequencing are not fully modelled."
        ),
        "collateral_rules_observed_date": COLLATERAL_RULES_OBSERVED_DATE,
        "ordinary_pm_collateral_rates": ORDINARY_PM_COLLATERAL_RATES,
        "pmpro_first_tier_cap_usd": PMPRO_FIRST_TIER_CAP_USD,
        "symbols": valid,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_portfolio_margin_carry_validation.json")
    args = ap.parse_args()
    result = run_validation(Path(args.artifact_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False))
    worst_negative = sorted(
        (
            (v["negative_balance"]["interest_drag_annualized"], k)
            for k, v in result["symbols"].items()
        ),
        reverse=True,
    )[:5]
    lowest_margin = sorted(
        (
            (v["portfolio_margin"]["ordinary_pm_asset_collateral"]["min_unimmr"], k)
            for k, v in result["symbols"].items()
        )
    )[:5]
    print(json.dumps({
        "worst_negative_balance_drag_annual_pct": [
            {"symbol": s, "drag_pct": round(100.0 * x, 2)} for x, s in worst_negative
        ],
        "lowest_ordinary_pm_min_unimmr": [
            {"symbol": s, "min_unimmr": round(x, 2)} for x, s in lowest_margin
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
