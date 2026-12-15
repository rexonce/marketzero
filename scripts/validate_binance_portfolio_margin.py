"""Scenario diagnostics for Binance bStock collateral plus hedged equity perps.

This implements the public VIP 0-2 bStock risk-control logic approximately. It is
not a liquidation model and cannot use exact live collateral ratios while Binance's
parameter pages/APIs are region-restricted, so every result is a scenario stress
test rather than a statement of actual account eligibility.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

# Binance Margin Data indexed on 2026-12-15. These are Cross/Portfolio Margin
# collateral rates, not PM Pro tiered ratios; they can change without notice.
BINANCE_BSTOCK_COLLATERAL_RATES = {
    "QQQ": 0.70, "SPY": 0.70,
    "CRCL": 0.60, "GOOGL": 0.60, "MSTR": 0.60, "MU": 0.60,
    "NVDA": 0.60, "SKHY": 0.60, "SNDK": 0.60, "SOXL": 0.60, "SPCX": 0.60,
    "AMD": 0.50, "INTC": 0.50, "LITE": 0.50, "MRVL": 0.50,
    "SOXS": 0.50, "TSLA": 0.50,
}


def collateral_rate_map(symbols: list[str], default: float = 0.50) -> dict[str, float]:
    return {symbol: BINANCE_BSTOCK_COLLATERAL_RATES.get(symbol, default) for symbol in symbols}


from scripts.validate_binance_samevenue_carry import (
    SYMBOLS,
    fixed_quantity_step_returns,
    load_panels,
    select_by_training_funding,
)


def liquidity_class(collateral_rate: float) -> str:
    if collateral_rate >= 0.60:
        return "high"
    if collateral_rate >= 0.40:
        return "medium"
    return "low"


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def simulate_portfolio_margin_controls(
    panels: dict[str, pd.DataFrame],
    common: pd.DatetimeIndex,
    selected: list[str],
    start: pd.Timestamp,
    collateral_rate: float | dict[str, float],
    external_cash_fraction: float = 0.0,
    end: pd.Timestamp | None = None,
    pair_notional_usd: float = 12_500.0,
) -> dict:
    """Simulate coarse VIP 0-2 bStock restriction triggers for fixed hedges."""
    if isinstance(collateral_rate, dict):
        rate_by_symbol = dict(collateral_rate)
        scalar_rate = min(float(v) for v in rate_by_symbol.values()) if rate_by_symbol else 0.0
    else:
        scalar_rate = float(collateral_rate)
        rate_by_symbol = {}
    series = []
    for base in selected:
        panel = panels[base].reindex(common).dropna(subset=["spot", "perp"])
        panel = panel[panel.index >= start]
        if end is not None:
            panel = panel[panel.index < end]
        if len(panel) < 2:
            continue
        first = panel.iloc[0]
        spot_qty = 1.0 / float(first["spot"])
        perp_qty = 1.0 / float(first["perp"])
        z = fixed_quantity_step_returns(panel)
        frame = pd.DataFrame(index=panel.index)
        frame["spot_value"] = spot_qty * panel["spot"].astype(float)
        frame["perp_value"] = perp_qty * panel["perp"].astype(float)
        frame["perp_cash_pnl"] = (
            -perp_qty * (panel["perp"].astype(float) - float(first["perp"]))
            + z["funding_ret"].cumsum()
        )
        frame["collateral_rate"] = float(rate_by_symbol.get(base, scalar_rate))
        series.append(frame)
    if not series:
        return {}
    # Use the union and forward-fill missing marks. Intersecting the grids would
    # delete a settlement timestamp whenever an unrelated pair is suspended or
    # missing that candle, incorrectly erasing the cash funding payment from
    # margin equity. Forward-filled marks are explicitly scenario approximations.
    index = series[0].index
    for frame in series[1:]:
        index = index.union(frame.index)
    if not len(index):
        return {}
    aligned = [frame.reindex(index).ffill() for frame in series]
    spot = np.vstack([frame["spot_value"].to_numpy(float) for frame in aligned])
    perp = np.vstack([frame["perp_value"].to_numpy(float) for frame in aligned])
    perp_cash = np.vstack([frame["perp_cash_pnl"].to_numpy(float) for frame in aligned])
    collateral_rates = np.vstack([frame["collateral_rate"].to_numpy(float) for frame in aligned])
    if np.isnan(spot).any() or np.isnan(perp).any() or np.isnan(perp_cash).any():
        raise RuntimeError("incomplete portfolio margin scenario panel")

    initial_pairs = len(series)
    external_cash = float(external_cash_fraction) * initial_pairs
    rows = []
    for k, ts in enumerate(index):
        spot_now = spot[:, k]
        perp_now = perp[:, k]
        spot_value = float(spot_now.sum())
        rates_now = collateral_rates[:, k]
        pair_net = rates_now * spot_now - perp_now
        adjusted_bstock_nav = float((rates_now * spot_now).sum())
        total_adjusted_equity = adjusted_bstock_nav + external_cash + float(perp_cash[:, k].sum())
        if total_adjusted_equity <= 1e-12:
            leverage_abs = np.inf
            leverage_signed = np.inf
            bstock_ratio = np.inf
        else:
            leverage_abs = float(np.abs(pair_net).sum() / total_adjusted_equity)
            leverage_signed = float(abs(pair_net.sum()) / total_adjusted_equity)
            bstock_ratio = float(adjusted_bstock_nav / total_adjusted_equity)
        rows.append({
            "ts": ts,
            "adjusted_bstock_nav": adjusted_bstock_nav,
            "total_adjusted_equity": total_adjusted_equity,
            "bstock_collateral_ratio": bstock_ratio,
            "effective_leverage_abs": leverage_abs,
            "effective_leverage_signed": leverage_signed,
        })
    out = pd.DataFrame(rows).set_index("ts")
    klass = liquidity_class(min(float(frame["collateral_rate"].iloc[0]) for frame in series))
    threshold = {"low": 2.0, "medium": 5.0}.get(klass, np.inf)
    normalized_abs_min = 100.0 / float(pair_notional_usd)
    ratio_trigger = (out["bstock_collateral_ratio"] >= 0.60) & (out["adjusted_bstock_nav"] >= normalized_abs_min)
    leverage_abs_trigger = out["effective_leverage_abs"] > threshold
    leverage_signed_trigger = out["effective_leverage_signed"] > threshold
    out["restricted_abs"] = ratio_trigger & leverage_abs_trigger
    out["restricted_signed"] = ratio_trigger & leverage_signed_trigger
    first_restricted = out.index[out["restricted_abs"]].min() if out["restricted_abs"].any() else None
    first_restricted_close = (
        str(first_restricted + pd.Timedelta(hours=1)) if first_restricted is not None else None
    )
    return {
        "collateral_rate": collateral_rate,
        "liquidity_class": klass,
        "leverage_threshold": None if not np.isfinite(threshold) else threshold,
        "external_cash_fraction": external_cash_fraction,
        "pair_notional_usd": pair_notional_usd,
        "rows": int(len(out)),
        "min_total_adjusted_equity": _finite_or_none(out["total_adjusted_equity"].min()),
        "max_bstock_collateral_ratio": _finite_or_none(out["bstock_collateral_ratio"].max()),
        "max_effective_leverage_abs": _finite_or_none(out["effective_leverage_abs"].max()),
        "max_effective_leverage_signed": _finite_or_none(out["effective_leverage_signed"].max()),
        "restricted_fraction_abs": float(out["restricted_abs"].mean()),
        "restricted_fraction_signed": float(out["restricted_signed"].mean()),
        "first_restricted_abs": first_restricted_close,
        "nonpositive_equity_seen": bool((out["total_adjusted_equity"] <= 0.0).any()),
        "caveat": "scenario approximation only; exact collateral ratios, equity definitions, liquidation, auto-deleveraging, interest, and production portfolio-margin netting are not available/modelled",
    }


def run(root: Path) -> dict:
    panels, common = load_panels(root, SYMBOLS)
    if common is None or not len(common):
        raise RuntimeError("no overlapping Binance panels")
    selected, _ = select_by_training_funding(panels, pd.Timestamp("2026-10-15"), 8)
    if not selected:
        raise RuntimeError("no eligible training funding observations for causal margin-validation selection")
    start = pd.Timestamp("2026-10-16")
    scenarios = {}
    for rate in [0.8, 0.6, 0.5, 0.4, 0.3]:
        for cash in [0.0, 0.2, 0.5]:
            scenarios[f"cr{int(rate * 100)}_cash{int(cash * 100)}"] = simulate_portfolio_margin_controls(
                panels, common, selected, start, rate, cash
            )
    exact_rates = collateral_rate_map(selected)
    for cash in [0.0, 0.2, 0.5]:
        scenarios[f"exact_indexed_cash{int(cash * 100)}"] = simulate_portfolio_margin_controls(
            panels, common, selected, start, exact_rates, cash
        )
    return {
        "selected_top8": selected,
        "indexed_collateral_rates_2026-12-15": exact_rates,
        "official_rule_summary": "VIP0-2 restrictions require bStock adjusted collateral share >=60%, absolute bStock collateral >=$100, and low/medium net-exposure effective leverage above 2x/5x; Portfolio Margin includes futures offsets",
        "scenarios": scenarios,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_portfolio_margin_validation.json")
    args = ap.parse_args()
    result = run(Path(args.artifact_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        key: {
            "class": value["liquidity_class"],
            "max_lev_abs": None if value["max_effective_leverage_abs"] is None else round(value["max_effective_leverage_abs"], 2),
            "restricted_frac_abs": round(value["restricted_fraction_abs"], 3),
        }
        for key, value in result["scenarios"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
