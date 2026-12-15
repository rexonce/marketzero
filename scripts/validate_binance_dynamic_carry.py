"""Validate externally motivated causal funding-regime gating for Binance equity carry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.validate_binance_samevenue_carry import (
    SYMBOLS,
    fixed_quantity_step_returns,
    load_dividend_events,
    load_panels,
    load_split_events,
)

STRATEGIES = {
    # Thresholds are annualized trailing-funding rates. They are chosen from
    # external industry research priors, not optimized in-sample: steady carry
    # around 15%, event-grade around 30%, with multi-day minimum holds.
    "steady_15_enter_5_exit_7d": {"enter_ann": 0.15, "exit_ann": 0.05, "min_hold_hours": 24 * 7},
    "event_30_enter_10_exit_7d": {"enter_ann": 0.30, "exit_ann": 0.10, "min_hold_hours": 24 * 7},
    "patient_20_enter_10_exit_14d": {"enter_ann": 0.20, "exit_ann": 0.10, "min_hold_hours": 24 * 14},
}


def causal_trailing_funding_ann_from_events(
    funding: pd.DataFrame,
    index: pd.DatetimeIndex,
    window_hours: int = 72,
    min_events: int = 6,
) -> pd.Series:
    """Exact trailing mean of settlement events knowable at each candle boundary."""
    if funding is None or not len(funding):
        return pd.Series(np.nan, index=index)
    ordered = funding.copy()
    ordered["time"] = pd.to_datetime(ordered["time"])
    ordered = ordered.sort_values("time")
    times = ordered["time"].reset_index(drop=True)
    rates = pd.to_numeric(ordered["funding_rate"], errors="coerce").to_numpy(dtype=float)
    time_values = times.to_numpy()
    out = []
    window = pd.Timedelta(hours=int(window_hours))
    for ts in index:
        end = int(np.searchsorted(time_values, np.datetime64(ts), side="right"))
        start = int(np.searchsorted(time_values, np.datetime64(ts - window), side="right"))
        win = rates[start:end]
        win = win[np.isfinite(win)]
        out.append(float(win.mean() * 3.0 * 365.0) if len(win) >= int(min_events) else np.nan)
    return pd.Series(out, index=index)


def causal_trailing_funding_ann(panel: pd.DataFrame, window_hours: int = 72, min_events: int = 6) -> pd.Series:
    """Annualized mean of settlement rates knowable by each candle close."""
    events = panel["fund_event"] if "fund_event" in panel else panel["fund"].replace(0.0, np.nan)
    trailing = events.rolling(f"{int(window_hours)}h", min_periods=min_events).mean()
    return trailing * 3.0 * 365.0


def gated_active_mask(trailing_ann: pd.Series, enter_ann: float, exit_ann: float, min_hold_hours: int) -> pd.Series:
    """Next-bar causal hysteresis mask; no future funding or prices are used."""
    active = []
    state = False
    entry_i = -10**9
    values = trailing_ann.to_numpy(dtype=float)
    for i in range(len(trailing_ann)):
        if i > 0 and np.isfinite(values[i - 1]):
            if not state and values[i - 1] >= float(enter_ann):
                state = True
                entry_i = i
            elif state and (trailing_ann.index[i] - trailing_ann.index[entry_i]) >= pd.Timedelta(hours=int(min_hold_hours)) and values[i - 1] < float(exit_ann):
                state = False
        active.append(state)
    return pd.Series(active, index=trailing_ann.index)


def segment_step_returns(
    panel: pd.DataFrame,
    active: pd.Series,
    roundtrip_cost_bps: float,
    dividend_events: list[dict] | None = None,
    split_events: list[dict] | None = None,
) -> tuple[pd.Series, dict]:
    """Evaluate active contiguous segments with the pre-entry close as quantity baseline."""
    pieces = []
    total_price = 0.0
    total_funding = 0.0
    total_dividend = 0.0
    roundtrips = 0
    a = active.to_numpy(dtype=bool)
    i = 0
    while i < len(panel):
        if not a[i]:
            i += 1
            continue
        start = i
        while i < len(panel) and a[i]:
            i += 1
        end = i
        if start == 0 or end - start < 1:
            continue
        segment = panel.iloc[start - 1:end].copy()
        z = fixed_quantity_step_returns(segment, dividend_events=dividend_events, split_events=split_events)
        step = (z["price_ret"] + z["funding_ret"] + z["dividend_ret"]).iloc[1:].copy()
        if len(step):
            step.iloc[0] -= float(roundtrip_cost_bps) / 10_000.0
            pieces.append(step)
            total_price += float(z["price_ret"].iloc[1:].sum())
            total_funding += float(z["funding_ret"].iloc[1:].sum())
            total_dividend += float(z["dividend_ret"].iloc[1:].sum())
            roundtrips += 1
    if not pieces:
        return pd.Series(0.0, index=panel.index), {"price": 0.0, "funding": 0.0, "dividend_leakage": 0.0, "roundtrips": 0}
    out = pd.Series(0.0, index=panel.index)
    for piece in pieces:
        out.loc[piece.index] += piece.to_numpy(dtype=float)
    return out, {"price": total_price, "funding": total_funding, "dividend_leakage": total_dividend, "roundtrips": roundtrips}


def evaluate_dynamic_strategy(
    panels: dict[str, pd.DataFrame],
    common: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    roundtrip_cost_bps: float,
    enter_ann: float,
    exit_ann: float,
    min_hold_hours: int,
    window_hours: int = 72,
    funding_events: dict[str, pd.DataFrame] | None = None,
    dividend_events: dict[str, list[dict]] | None = None,
    split_events: dict[str, list[dict]] | None = None,
) -> dict:
    rows = []
    details = {}
    active_fractions = []
    for base, full in panels.items():
        # Keep each pair's native candle grid. Reindexing to a shared intersection
        # would erase funding cashflows when an unrelated pair is missing a candle.
        history = full.copy()
        if end is not None:
            history = history[history.index < end]
        trailing_history = causal_trailing_funding_ann(history, window_hours=window_hours)
        panel = history[history.index >= start]
        if len(panel) < 100:
            continue
        # The trailing state may use settlements before the measurement start,
        # but the position state itself starts flat and entries occur only after
        # the measurement boundary, so entry costs remain inside validation.
        if funding_events is not None:
            trailing = causal_trailing_funding_ann_from_events(
                funding_events.get(base), panel.index, window_hours=window_hours,
            )
        else:
            trailing = trailing_history.reindex(panel.index)
        active = gated_active_mask(trailing, enter_ann, exit_ann, min_hold_hours)
        step, detail = segment_step_returns(
            panel, active, roundtrip_cost_bps,
            dividend_events=(dividend_events or {}).get(base, []),
            split_events=(split_events or {}).get(base, []),
        )
        detail["active_fraction"] = float(active.mean())
        detail["total"] = float(step.sum())
        details[base] = detail
        rows.append(step)
        active_fractions.append(float(active.mean()))
    if not rows:
        return {}
    portfolio = pd.concat(rows, axis=1).mean(axis=1)
    if len(portfolio.index) > 1:
        bar_seconds = float(pd.Series(portfolio.index).diff().dropna().dt.total_seconds().median())
    else:
        bar_seconds = 3600.0
    days = max(((portfolio.index[-1] - portfolio.index[0]).total_seconds() + bar_seconds) / 86400.0, 1e-9)
    std = float(portfolio.std())
    equity = portfolio.cumsum()
    peaks = np.maximum.accumulate(np.r_[0.0, equity.to_numpy(dtype=float)])[1:]
    return {
        "total_return": float(portfolio.sum()),
        "annualized_simple_return": float(portfolio.sum() * 365.0 / days),
        "sharpe": float(portfolio.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "max_drawdown": float((peaks - equity.to_numpy(dtype=float)).max()),
        "mean_active_fraction": float(np.mean(active_fractions)),
        "roundtrips": int(sum(x["roundtrips"] for x in details.values())),
        "mean_price_pnl_when_active": float(np.mean([x["price"] for x in details.values()])),
        "mean_funding_pnl_when_active": float(np.mean([x["funding"] for x in details.values()])),
        "mean_dividend_leakage": float(np.mean([x["dividend_leakage"] for x in details.values()])),
        "n_pairs": len(rows),
        "days": float(days),
        "pairs": details,
    }


def run_validation(root: Path) -> dict:
    panels, common, funding_events = load_panels(root, SYMBOLS, include_funding=True)
    if common is None or not len(common):
        raise RuntimeError("no overlapping Binance spot/perp panels")
    start = pd.Timestamp("2026-10-16")
    dividend_events = load_dividend_events(root / "binance_equity_dividend_events.jsonl")
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    scenarios = {}
    for name, cfg in STRATEGIES.items():
        scenarios[name] = evaluate_dynamic_strategy(
            panels, common, start, None, 28.0,
            enter_ann=cfg["enter_ann"], exit_ann=cfg["exit_ann"], min_hold_hours=cfg["min_hold_hours"],
            funding_events=funding_events, dividend_events=dividend_events, split_events=split_events,
        )
    return {
        "method": "next-bar causal hysteresis using trailing 72h mean funding; 28bps roundtrip cost; fixed segment quantities with pre-entry baseline",
        "threshold_source": "externally motivated steady/event/patient scenarios, not grid-optimized",
        "scenarios": scenarios,
        "caveat": "short October-December sample; reconstructed December funding is not yet validated against the monthly archive; financing, dividends, haircuts, liquidation and exact book-impact execution are excluded",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_dynamic_carry_validation.json")
    args = ap.parse_args()
    result = run_validation(Path(args.artifact_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        name: {
            "total_pct": round(100.0 * x.get("total_return", 0.0), 3),
            "ann_pct": round(100.0 * x.get("annualized_simple_return", 0.0), 2),
            "sharpe": round(x.get("sharpe", 0.0), 2),
            "active": round(x.get("mean_active_fraction", 0.0), 2),
            "roundtrips": x.get("roundtrips", 0),
        }
        for name, x in result["scenarios"].items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
