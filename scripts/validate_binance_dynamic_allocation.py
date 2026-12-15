"""Validate low-churn Binance same-venue funding-carry allocation rules."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_samevenue_carry import (
    LEVERAGED_OR_INVERSE_SYMBOLS,
    load_dividend_events,
    load_pair,
    load_split_events,
    merge_dividend_event_maps,
)
from scripts.validate_xstock_basis_carry import replay_fixed_quantity_basis_carry


def trailing_funding(panel: pd.DataFrame, boundary: pd.Timestamp, days: int = 14, lag_days: float = 0.0) -> float:
    end = pd.Timestamp(boundary) - pd.Timedelta(days=float(lag_days))
    window = panel[(panel.index < end) & (panel.index >= end - pd.Timedelta(days=days))]
    if len(window) < int(days * 24 * 0.8):
        return float("nan")
    return float(window["fund"].mean())


def trailing_spot_volume(root: Path, base: str, boundary: pd.Timestamp, days: int = 14) -> float:
    path = root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv"
    try:
        df = pd.read_csv(path, usecols=["open_time", "quote_volume"])
        df["date"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit="ms")
        window = df[(df["date"] < boundary) & (df["date"] >= boundary - pd.Timedelta(days=days))]
        if not len(window):
            return float("nan")
        # Median hourly volume is a conservative liquidity screen. Mean volume is
        # dominated by a few launch/event spikes and can make a thinly traded token
        # appear continuously executable.
        return float(pd.to_numeric(window["quote_volume"], errors="coerce").median())
    except Exception:
        return float("nan")


def causal_scores(panels: dict[str, pd.DataFrame], root: Path, boundary: pd.Timestamp,
                  min_spot_volume: float = 0.0, funding_lag_days: float = 0.0) -> pd.Series:
    rows = {}
    for base, panel in panels.items():
        recent = panel[(panel.index < pd.Timestamp(boundary)) & (panel.index >= pd.Timestamp(boundary) - pd.Timedelta(hours=24))]
        if not len(recent):
            continue
        volume = trailing_spot_volume(root, base, boundary)
        if np.isfinite(volume) and volume < float(min_spot_volume):
            continue
        rows[base] = trailing_funding(panel, boundary, lag_days=funding_lag_days)
    out = pd.Series(rows, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    return out[out > 0.0].sort_values(ascending=False)


def build_allocation_schedule(
    panels: dict[str, pd.DataFrame],
    root: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    top_n: int,
    buffer: int = 0,
    static: bool = False,
    min_spot_volume: float = 0.0,
    rebalance_days: int = 7,
    funding_lag_days: float = 0.0,
) -> tuple[dict[str, pd.Series], list[dict]]:
    boundaries = list(pd.date_range(start, end - pd.Timedelta(hours=1), freq=f"{int(rebalance_days)}D"))
    desired = {base: pd.Series(0.0, index=panel.index) for base, panel in panels.items()}
    current: list[str] = []
    rows = []
    for bi, boundary in enumerate(boundaries):
        scores = causal_scores(panels, root, boundary, min_spot_volume, funding_lag_days)
        if static and bi:
            selected = current
        elif buffer and current:
            keep = [base for base in current if base in scores.index[: top_n + buffer]]
            additions = [base for base in scores.index if base not in keep][: max(0, top_n - len(keep))]
            selected = (keep + additions)[:top_n]
        else:
            selected = list(scores.index[:top_n])
        turnover = (len(set(current) - set(selected)) + len(set(selected) - set(current))) / max(float(top_n), 1.0)
        rows.append({
            "boundary": boundary.isoformat(), "selected": selected,
            "replacement_turnover_fraction": float(turnover),
            "top_score_bp_per_hour": float(scores.iloc[0] * 1e4) if len(scores) else None,
        })
        current = selected
        for base, series in desired.items():
            loc = int(series.index.searchsorted(boundary, side="right"))
            if loc < len(series):
                series.iloc[loc:] = 1.0 / len(selected) if selected and base in selected else 0.0
    # Force a terminal exit so cost comparisons include the final round trip.
    for series in desired.values():
        if len(series):
            series.iloc[-1] = 0.0
    return desired, rows


def dividend_amounts_on_grid(index: pd.DatetimeIndex, events: list[dict] | None) -> np.ndarray:
    amounts = np.zeros(len(index), dtype=np.float64)
    for event in events or []:
        if not event.get("special_funding_time"):
            continue
        loc = int(index.searchsorted(pd.Timestamp(event["special_funding_time"]), side="left"))
        if 0 <= loc < len(index):
            amounts[loc] += float(event.get("cash_amount_usd", 0.0))
    return amounts


def evaluate_allocation(
    panels: dict[str, pd.DataFrame],
    desired: dict[str, pd.Series],
    dividend_events: dict[str, list[dict]],
    *,
    spot_cost_bps: float = 10.0,
    perp_cost_bps: float = 4.0,
    evaluation_start: pd.Timestamp | None = None,
    financing_annual_rate: float = 0.035,
) -> dict:
    portfolio = None
    totals = {"price": 0.0, "funding": 0.0, "cost": 0.0, "dividend": 0.0, "financing": 0.0}
    used = 0
    for base, panel in panels.items():
        desired_series = desired[base].reindex(panel.index).fillna(0.0)
        if float(desired_series.abs().sum()) == 0.0:
            continue
        pair = pd.DataFrame({
            "close": panel["perp"],
            "close_spot": panel["spot"],
            "funding": panel["fund"],
        }, index=panel.index)
        result = replay_fixed_quantity_basis_carry(
            pair, desired_series,
            spot_cost_bps=spot_cost_bps,
            perp_cost_bps=perp_cost_bps,
            return_series=True,
            bar_seconds=3600.0,
            bars_per_year=24.0 * 365.0,
            dividend_amounts=dividend_amounts_on_grid(panel.index, dividend_events.get(base)),
            perp_dividend_passthrough=True,
            financing_annual_rate=financing_annual_rate,
        )
        step = result["step_pnl"]
        portfolio = step if portfolio is None else portfolio.add(step, fill_value=0.0)
        totals["price"] += float(result["price_pnl"])
        totals["funding"] += float(result["funding_pnl"])
        totals["cost"] += float(result["cost_pnl"])
        totals["dividend"] += float(result["dividend_pnl"])
        totals["financing"] += float(result["financing_pnl"])
        used += 1
    if portfolio is None:
        if not panels:
            return {}
        # An all-cash schedule is a valid allocation decision, not missing data.
        # Score it as a zero-return portfolio over the union of observable bars.
        calendar = sorted(set().union(*(set(panel.index) for panel in panels.values())))
        if not calendar:
            return {}
        portfolio = pd.Series(0.0, index=pd.DatetimeIndex(calendar))
    if evaluation_start is not None:
        portfolio = portfolio[portfolio.index >= evaluation_start]
    if not len(portfolio):
        return {}
    days = max((portfolio.index[-1] - portfolio.index[0]).total_seconds() / 86400.0, 1e-9)
    std = float(portfolio.std())
    return {
        "total_return": float(portfolio.sum()),
        "bars": int(len(portfolio)),
        "annualized_simple_return": float(portfolio.sum() * 365.0 / days),
        "sharpe": float(portfolio.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "price_pnl": totals["price"],
        "funding_pnl": totals["funding"],
        "cost_pnl": totals["cost"],
        "dividend_pnl": totals["dividend"],
        "financing_pnl": totals["financing"],
        "financing_annual_rate": float(financing_annual_rate),
        "pair_count": used,
    }


def load_full_history_panels(root: Path, symbols: list[str], data_start: pd.Timestamp,
                             end: pd.Timestamp, min_rows: int = 1) -> dict[str, pd.DataFrame]:
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    panels = {}
    for base in symbols:
        try:
            panel, _ = load_pair(root, base, split_events)
            panel = panel[(panel.index >= data_start) & (panel.index < end)]
            # Do not gate membership on the number of rows available by the
            # backtest end: that future coverage would change the universe
            # retroactively. Causal trailing-history checks decide when a
            # newly listed pair becomes eligible.
            if len(panel) >= int(min_rows):
                panels[base] = panel
        except Exception:
            continue
    return panels


def run_validation(
    root: Path,
    universe_path: Path,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    data_start: pd.Timestamp | None = None,
) -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    start = pd.Timestamp("2026-08-01") if start is None else pd.Timestamp(start)
    end = pd.Timestamp("2026-12-01") if end is None else pd.Timestamp(end)
    data_start = pd.Timestamp("2026-06-01") if data_start is None else pd.Timestamp(data_start)
    panels = load_full_history_panels(root, symbols, data_start, end)
    dividend_events = merge_dividend_event_maps(
        load_dividend_events(root / "binance_equity_dividend_events_expanded.jsonl"),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    scenarios = {}
    schedule_meta = {}
    configs = []
    for top_n in [8, 12, 16]:
        configs.append((f"weekly_top{top_n}", top_n, 0, False, 0.0, 7))
        configs.append((f"weekly_top{top_n}_buffer{top_n // 2}", top_n, top_n // 2, False, 0.0, 7))
    for top_n in [8, 12]:
        configs.append((f"monthly_liquid100k_top{top_n}", top_n, 0, False, 100_000.0, 28))
        configs.append((f"monthly_liquid100k_top{top_n}_buffer{top_n // 2}", top_n, top_n // 2, False, 100_000.0, 28))
    for top_n in [4, 8, 12]:
        configs.append((f"static_liquid100k_top{top_n}", top_n, 0, True, 100_000.0, 7))
    stockonly_panels = {base: panel for base, panel in panels.items() if base not in LEVERAGED_OR_INVERSE_SYMBOLS}
    for top_n in [3, 4]:
        configs.append((f"static_stockonly_liquid100k_top{top_n}", top_n, 0, True, 100_000.0, 7))
    configs.extend([
        ("static_stockonly_liquid100k_top3_fundinglag30d", 3, 0, True, 100_000.0, 7, 30.0),
        ("weekly_liquid100k_top8_fundinglag30d", 8, 0, False, 100_000.0, 7, 30.0),
    ])
    for config in configs:
        name, top_n, buffer, static, liquidity, rebalance_days = config[:6]
        funding_lag_days = config[6] if len(config) > 6 else 0.0
        scenario_panels = stockonly_panels if name.startswith("static_stockonly_") else panels
        desired, rows = build_allocation_schedule(
            scenario_panels, root, start, end,
            top_n=top_n, buffer=buffer, static=static, min_spot_volume=liquidity,
            rebalance_days=rebalance_days, funding_lag_days=funding_lag_days,
        )
        scenarios[name] = evaluate_allocation(scenario_panels, desired, dividend_events, evaluation_start=start)
        schedule_meta[name] = {
            "mean_replacement_turnover_fraction": float(np.mean([row["replacement_turnover_fraction"] for row in rows])) if rows else 0.0,
            "rows": rows,
        }
    return {
        "caveat": "exact fixed-quantity hourly replay on the currently active overlap universe with point-in-time listing eligibility; delisted-contract survivorship, ordinary/ETF dividend approximation, execution participation/depth, liquidation, margin, and corporate-action pauses remain unresolved",
        "start": str(start), "end": str(end), "data_start": str(data_start), "cohort_count": len(panels),
        "scenarios": scenarios,
        "schedules": schedule_meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--out", default="artifacts/research_loop/binance_dynamic_allocation_validation.json")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--data-start", default=None)
    args = ap.parse_args()
    result = run_validation(
        Path(args.artifact_root), Path(args.universe),
        start=args.start, end=args.end, data_start=args.data_start,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        name: {
            "total_pct": round(v["total_return"] * 100.0, 3),
            "ann_pct": round(v["annualized_simple_return"] * 100.0, 2),
            "sharpe": round(v["sharpe"], 2),
            "cost_pct": round(v["cost_pnl"] * 100.0, 3),
        }
        for name, v in result["scenarios"].items() if v
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
