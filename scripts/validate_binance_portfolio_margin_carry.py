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


def daily_negative_balance_interest(
    total_cash: pd.Series,
    annual_interest_rate: float,
    negative_threshold: float,
) -> tuple[pd.Series, pd.Series]:
    """Charge 00:00 UTC negative-balance interest, inserting missing assessments.

    Input cash is a cumulative wallet-balance path. Market-data gaps do not stop
    the venue's daily assessment clock, so midnight timestamps missing from the
    candle grid are inserted and cash is carried forward from the last observable
    balance. Returned series use the union of observation and assessment times.
    """
    if total_cash.empty:
        empty = pd.Series(dtype=float)
        return empty, empty
    first = pd.Timestamp(total_cash.index[0])
    last = pd.Timestamp(total_cash.index[-1])
    first_midnight = first.normalize()
    if first_midnight < first:
        first_midnight += pd.Timedelta(days=1)
    midnights = pd.date_range(first_midnight, last, freq="D")
    assessment_index = total_cash.index.union(midnights).sort_values()
    cash = total_cash.reindex(assessment_index).ffill()
    interest = pd.Series(0.0, index=assessment_index)
    chargeable = pd.Series(0.0, index=assessment_index)
    cumulative_interest = 0.0
    midnight_mask = (
        (assessment_index.hour == 0)
        & (assessment_index.minute == 0)
        & (assessment_index.second == 0)
        & (assessment_index.microsecond == 0)
    )
    for pos in np.flatnonzero(midnight_mask):
        cash_now = float(cash.iloc[pos]) - cumulative_interest
        chargeable_now = max(-cash_now - float(negative_threshold), 0.0)
        chargeable.iloc[pos] = chargeable_now
        if chargeable_now > 0.0:
            charge = chargeable_now * float(annual_interest_rate) / 365.0
            interest.iloc[pos] = charge
            cumulative_interest += charge
    return interest, chargeable


def cumulative_events_through_index(events: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Cumulative event total through each output timestamp, including events in gaps."""
    if events.empty:
        return pd.Series(0.0, index=index)
    cumulative = events.sort_index().cumsum()
    combined = cumulative.index.union(index).sort_values()
    aligned = cumulative.reindex(combined).ffill().fillna(0.0)
    return aligned.reindex(index).fillna(0.0)


def distribute_events_to_index(events: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Assign discrete event amounts to the first output row at/after each event."""
    out = pd.Series(0.0, index=index)
    if events.empty or not len(index):
        return out
    nonzero = events[events != 0.0].sort_index()
    for ts, amount in nonzero.items():
        loc = int(index.searchsorted(pd.Timestamp(ts), side="left"))
        if loc < len(index):
            out.iloc[loc] += float(amount)
    return out


def negative_balance_diagnostics(
    steps: pd.DataFrame,
    annual_interest_rate: float = 0.035,
    cash_buffer: float = 0.0,
    negative_threshold: float = 0.0,
) -> tuple[pd.Series, dict]:
    """Approximate daily Portfolio-Margin negative-USDT-balance interest.

    Binance's futures wallet balance changes with realized PnL, funding, fees,
    liquidation and transfers; it does not include unrealized PnL from an open
    position. The cash balance here therefore includes funding and explicit
    cashflow columns such as ``dividend_cash_ret``, ``fee_cash_ret`` or
    ``realized_cash_ret``, but not mark-to-market short-perp losses. Interest
    is charged only on the portion of a negative balance above the venue/VIP
    threshold at 00:00 UTC and accrued interest compounds into later balances.
    Exact transfer, aggregate-balance, auto-repay, liquidation-realization and
    collateral-index behavior remain outside this scenario diagnostic.
    """
    base_cash = pd.Series(float(cash_buffer), index=steps.index)
    for column in ["funding_ret", "dividend_cash_ret", "fee_cash_ret", "realized_cash_ret"]:
        if column in steps:
            base_cash = base_cash + steps[column].fillna(0.0).cumsum()
    interest, chargeable = daily_negative_balance_interest(
        base_cash, annual_interest_rate, negative_threshold
    )
    midnight = chargeable.index.to_series().dt.time == pd.Timestamp("00:00").time()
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


def portfolio_margin_account_path(
    aligned_steps: dict[str, pd.DataFrame],
    weights: dict[str, float],
    collateral_rates: dict[str, float] | None = None,
    mmr: float = 0.05,
    cash_buffer: float = 0.0,
    interest: pd.Series | None = None,
    entry_costs: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Portfolio-level unified-margin path for simultaneously active legs.

    Every leg must share the same hourly index. Inputs are fractions of total
    portfolio equity; the bStock haircut is applied per asset while unallocated
    cash counts at full value. This remains a scenario model: exact futures
    notional tiers, open-order loss, collateral-index composition, forced
    reduction sequencing, post-event drift of reinvested dividends, and
    corporate-action pauses are not represented.
    """
    if not aligned_steps:
        return pd.DataFrame()
    index = next(iter(aligned_steps.values())).index
    if any(not steps.index.equals(index) for steps in aligned_steps.values()):
        raise ValueError("aligned_steps must share an identical index")
    out = pd.DataFrame(index=index)
    adjusted = pd.Series(float(cash_buffer), index=index)
    maintenance = pd.Series(0.0, index=index)
    collateral_rates = collateral_rates or {}
    entry_costs = entry_costs or {}
    for base, steps in aligned_steps.items():
        weight = float(weights.get(base, 0.0))
        if weight == 0.0:
            continue
        spot0 = float(steps["spot_open"].iloc[0]) if "spot_open" in steps else float(steps["spot"].iloc[0])
        perp0 = float(steps["perp_open"].iloc[0]) if "perp_open" in steps else float(steps["perp"].iloc[0])
        spot_ratio = steps["spot"] / spot0
        perp_ratio = steps["perp"] / perp0
        funding_cash = steps["funding_ret"].cumsum()
        dividend_cash = (
            steps["dividend_cash_ret"].fillna(0.0).cumsum()
            if "dividend_cash_ret" in steps else 0.0
        )
        dividend_collateral = (
            steps["dividend_collateral_ret"].fillna(0.0).cumsum()
            if "dividend_collateral_ret" in steps else 0.0
        )
        collateral_rate = float(collateral_rates.get(base, 0.60))
        adjusted = adjusted + weight * (
            collateral_rate * (spot_ratio + dividend_collateral)
            + funding_cash
            + dividend_cash
            - (perp_ratio - 1.0)
        )
        maintenance = maintenance + abs(weight) * float(mmr) * perp_ratio
        adjusted = adjusted - float(entry_costs.get(base, 0.0))
    if interest is not None:
        adjusted = adjusted - cumulative_events_through_index(interest, index)
    out["adjusted_equity"] = adjusted
    out["maintenance_margin"] = maintenance
    out["unimmr"] = adjusted / maintenance.replace(0.0, np.nan)
    return out


def upward_liquidation_return(collateral_rate: float, mmr: float, cash_buffer: float = 0.0) -> float:
    """Approximate fixed-quantity upward price move at which adjusted equity meets maintenance.

    At one unit of initial spot and perp notional, a simultaneous upward return r
    changes haircut collateral by collateral_rate*(1+r) while the short-perp cash
    loss is r. Maintenance scales approximately as mmr*(1+r). Positive funding,
    fees, interest, basis divergence, open-order loss, and collateral-index caps
    are excluded, so this is a simplified boundary diagnostic rather than an exact
    exchange liquidation price.
    """
    numerator = float(cash_buffer) + float(collateral_rate) - float(mmr)
    denominator = 1.0 - float(collateral_rate) + float(mmr)
    return numerator / denominator if denominator > 0.0 else float("inf")


def aggregate_negative_balance_diagnostics(
    cash_paths: pd.DataFrame,
    annual_interest_rate: float = 0.035,
    cash_buffer: float = 0.0,
    negative_threshold: float = 0.0,
) -> tuple[pd.Series, dict]:
    """Measure negative-balance interest after cross-position cash offsets.

    ``cash_paths`` values are fractions of total portfolio equity. Columns are
    independent position-level USDT cash contributions; positive and negative
    columns offset before the venue-level negative-balance threshold is tested.
    Accrued interest compounds into later midnight balances.
    """
    if cash_paths.empty:
        total_cash = pd.Series(float(cash_buffer), index=cash_paths.index)
    else:
        total_cash = float(cash_buffer) + cash_paths.fillna(0.0).sum(axis=1)
    interest, chargeable = daily_negative_balance_interest(
        total_cash, annual_interest_rate, negative_threshold
    )
    midnight_mask = chargeable.index.to_series().dt.time == pd.Timestamp("00:00").time()
    midnight_chargeable = chargeable.loc[midnight_mask]
    detail = {
        "interest_drag_total": float(interest.sum()),
        "max_chargeable_negative_balance": float(midnight_chargeable.max()) if len(midnight_chargeable) else 0.0,
        "mean_chargeable_negative_balance": float(midnight_chargeable.mean()) if len(midnight_chargeable) else 0.0,
        "negative_midnight_fraction": float((midnight_chargeable > 0.0).mean()) if len(midnight_chargeable) else 0.0,
        "cash_buffer": float(cash_buffer),
        "negative_threshold": float(negative_threshold),
        "annual_interest_rate": float(annual_interest_rate),
    }
    return interest, detail


def portfolio_margin_path(
    steps: pd.DataFrame,
    collateral_rate: float,
    mmr: float,
    cash_buffer: float = 0.0,
    interest: pd.Series | None = None,
    collateral_index_discount: float = 0.0,
) -> pd.DataFrame:
    """Approximate unified-account equity and maintenance per initial pair notional.

    Reinvested dividend collateral is included at its event-time value; exact
    post-event price drift and corporate-action trading pauses are outside this
    scenario approximation.
    """
    out = pd.DataFrame(index=steps.index)
    spot_ratio = steps["spot"] / float(steps["spot"].iloc[0])
    perp_ratio = steps["perp"] / float(steps["perp"].iloc[0])
    funding_cash = steps["funding_ret"].cumsum()
    dividend_cash = (
        steps["dividend_cash_ret"].fillna(0.0).cumsum()
        if "dividend_cash_ret" in steps else 0.0
    )
    dividend_collateral = (
        steps["dividend_collateral_ret"].fillna(0.0).cumsum()
        if "dividend_collateral_ret" in steps else 0.0
    )
    interest_cash = cumulative_events_through_index(interest, steps.index) if interest is not None else 0.0
    futures_cash = funding_cash + dividend_cash - (perp_ratio - 1.0) - interest_cash
    collateral_value = (
        float(collateral_rate)
        * (spot_ratio + dividend_collateral)
        * (1.0 - float(collateral_index_discount))
    )
    out["adjusted_equity"] = float(cash_buffer) + collateral_value + futures_cash
    out["maintenance_margin"] = float(mmr) * perp_ratio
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
            "approx_upward_liquidation_return": float(upward_liquidation_return(
                spec["collateral_rate"], spec["mmr"], cash_buffer=cash_buffer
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
            "notional": "one unit of initial spot notional and one unit of initial perp notional",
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
    out.write_text(json.dumps(result, indent=2))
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
