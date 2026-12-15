"""Delayed public-archive replay for frozen Binance same-venue carry decisions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_samevenue_carry import (
    fixed_quantity_step_returns,
    load_dividend_events,
    load_pair,
    load_split_events,
    merge_dividend_event_maps,
)

ROUNDTRIP_COST_BPS = 28.0
FINANCING_ANNUAL_RATE = 0.035


def load_forward_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def first_executable_boundary(index: pd.DatetimeIndex, decision: dict) -> pd.Timestamp | None:
    """First candle boundary at/after both row creation and the frozen activation boundary."""
    raw_created = decision.get("created_utc") or decision.get("ts") or decision.get("decision_boundary")
    observed = pd.Timestamp(raw_created)
    if observed.tzinfo is not None:
        observed = observed.tz_convert(None)
    raw_boundary = decision.get("decision_boundary")
    frozen = None
    if raw_boundary:
        frozen = pd.Timestamp(raw_boundary)
        if frozen.tzinfo is not None:
            frozen = frozen.tz_convert(None)
    created = observed
    observed = max(created, frozen) if frozen is not None else created
    # A row written exactly at a candle open cannot be assumed to execute at
    # that same open. A pre-written frozen activation boundary can.
    side = "right" if frozen is None or created >= frozen else "left"
    loc = int(index.searchsorted(observed, side=side))
    if loc >= len(index):
        return None
    return pd.Timestamp(index[loc])


def trim_panel_to_funding_coverage(panel: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Drop price-only tail rows whose funding cashflows are not yet measurable."""
    if not len(funding) or "time" not in funding:
        return panel.iloc[:0]
    coverage_end = pd.Timestamp(funding["time"].max()).floor("min")
    return panel[panel.index <= coverage_end]


def replay_static_portfolio(
    panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    decision: dict,
    dividend_events: dict[str, list[dict]],
    split_events: dict[str, list[dict]],
    roundtrip_cost_bps: float = ROUNDTRIP_COST_BPS,
    financing_annual_rate: float = FINANCING_ANNUAL_RATE,
) -> dict:
    """Replay a frozen fixed-quantity portfolio once public archives become available."""
    portfolio = None
    details = {}
    entry_times = {}
    totals = {"price": 0.0, "funding": 0.0, "dividend": 0.0, "cost": 0.0, "financing": 0.0}
    active = {
        base: panels[base].sort_index()
        for base, raw_weight in sorted(weights.items())
        if float(raw_weight) != 0.0 and base in panels
    }
    missing = sorted(base for base, raw_weight in weights.items() if float(raw_weight) != 0.0 and base not in panels)
    if missing:
        return {"error": "incomplete frozen-portfolio coverage", "missing_symbols": missing}
    if not active:
        return {}
    coverage_end = min(panel.index.max() for panel in active.values())
    coverage_ends = {base: str(panel.index.max()) for base, panel in active.items()}
    unreplayed = []
    for base, weight in sorted(weights.items()):
        weight = float(weight)
        if weight == 0.0:
            continue
        panel = active[base]
        panel = panel[panel.index <= coverage_end]
        entry = first_executable_boundary(panel.index, decision)
        if entry is None:
            unreplayed.append(base)
            continue
        entry_loc = int(panel.index.get_loc(entry))
        entry_panel = panel.iloc[entry_loc:]
        if len(entry_panel) < 2:
            unreplayed.append(base)
            continue
        # Candle indexes are open times. Use the first post-write candle's own
        # open as the executable reference; using a pre-gap close would credit
        # movement that occurred before the position could have existed.
        reference = entry_panel.iloc[0]
        z = fixed_quantity_step_returns(
            entry_panel,
            dividend_events=dividend_events.get(base, []),
            split_events=split_events.get(base, []),
            spot_entry_price=float(reference["spot_open"]),
            perp_entry_price=float(reference["perp_open"]),
        )
        step = (z["price_ret"] + z["funding_ret"] + z["dividend_ret"]).astype(float) * weight
        cost = float(roundtrip_cost_bps) / 10_000.0 * abs(weight)
        step.iloc[0] -= cost
        elapsed_hours = step.index.to_series().diff().dt.total_seconds().fillna(3600.0) / 3600.0
        financing_step = -abs(weight) * float(financing_annual_rate) * elapsed_hours / (365.0 * 24.0)
        step = step + financing_step
        portfolio = step if portfolio is None else portfolio.add(step, fill_value=0.0)
        entry_times[base] = entry.isoformat()
        details[base] = {
            "weight": weight,
            "total": float(step.sum()),
            "price": float(z["price_ret"].sum() * weight),
            "funding": float(z["funding_ret"].sum() * weight),
            "dividend": float(z["dividend_ret"].sum() * weight),
            "cost": -cost,
            "financing": float(financing_step.sum()),
        }
        for key in ["price", "funding", "dividend", "cost", "financing"]:
            totals[key] += details[base][key]
    if unreplayed:
        return {"error": "incomplete frozen-portfolio replay", "unreplayed_symbols": sorted(unreplayed)}
    if portfolio is None or not len(portfolio):
        return {}
    std = float(portfolio.std())
    return {
        "total_return": float(portfolio.sum()),
        "sharpe": float(portfolio.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "bars": int(len(portfolio)),
        "start": str(portfolio.index[0]),
        "end": str(portfolio.index[-1]),
        "entry_times": entry_times,
        "coverage_end": str(coverage_end),
        "position_coverage_ends": coverage_ends,
        "price_pnl": totals["price"],
        "funding_pnl": totals["funding"],
        "dividend_pnl": totals["dividend"],
        "cost_pnl": totals["cost"],
        "financing_pnl": totals["financing"],
        "financing_annual_rate": float(financing_annual_rate),
        "pairs": details,
        "cost_model": "28bps conservative full round trip charged at entry plus constant financing/opportunity-cost drag; no liquidation or margin distress model",
    }


def summarize_latest_experiments(decisions: list[dict], decision_replays: list[dict]) -> dict:
    """Latest replay for each experiment, keyed independently of append order."""
    experiments = {}
    for item, replay in zip(decisions, decision_replays):
        experiment = item.get("experiment") or "unknown_experiment"
        experiments[experiment] = {
            "decision_boundary": replay.get("decision_boundary"),
            "decision_created_utc": replay.get("decision_created_utc"),
            "portfolios": replay.get("portfolios", {}),
        }
    return experiments


def run_replay(root: Path, decision_path: Path, out_path: Path) -> dict:
    decisions = load_forward_decisions(decision_path)
    if not decisions:
        raise RuntimeError(f"no forward decisions in {decision_path}")
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    dividend_events = merge_dividend_event_maps(
        load_dividend_events(root / "binance_equity_dividend_events_expanded.jsonl"),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    symbols = sorted({
        symbol
        for item in decisions
        for portfolio in item.get("portfolios", {}).values()
        for symbol in portfolio.get("weights", {})
    })
    panels = {}
    errors = {}
    for base in symbols:
        try:
            panel, funding = load_pair(root, base, split_events)
            panel = trim_panel_to_funding_coverage(panel, funding)
            if len(panel) < 2:
                raise RuntimeError("insufficient funding-covered price history")
            panels[base] = panel
        except Exception as exc:  # noqa: BLE001 - report incomplete public archive coverage
            errors[base] = str(exc)[:200]
    decision_replays = []
    for item in decisions:
        item_portfolios = {}
        for name, spec in item.get("portfolios", {}).items():
            item_portfolios[name] = replay_static_portfolio(
                panels, spec.get("weights", {}), item, dividend_events, split_events
            )
        decision_replays.append({
            "experiment": item.get("experiment"),
            "decision_boundary": item.get("decision_boundary"),
            "decision_created_utc": item.get("created_utc"),
            "portfolios": item_portfolios,
        })
    latest = decision_replays[-1]
    experiments = summarize_latest_experiments(decisions, decision_replays)
    result = {
        "decision_boundary": latest["decision_boundary"],
        "decision_created_utc": latest["decision_created_utc"],
        "research_only": True,
        "validation_passed": False,
        "caveat": "delayed public-archive prospective replay; Binance realtime futures data remain unavailable from this region, so this is not executable production monitoring",
        "symbols": symbols,
        "errors": errors,
        "portfolios": latest["portfolios"],
        "experiments": experiments,
        "decision_replays": decision_replays,
        "ts": pd.Timestamp.utcnow().isoformat(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--decisions", default="artifacts/binance_samevenue_forward/decisions.jsonl")
    ap.add_argument("--out", default="artifacts/binance_samevenue_forward/status.json")
    args = ap.parse_args()
    result = run_replay(Path(args.artifact_root), Path(args.decisions), Path(args.out))
    experiment_portfolios = {}
    for experiment, summary in result["experiments"].items():
        for name, replay in summary["portfolios"].items():
            key = f"{experiment}:{name}"
            experiment_portfolios[key] = None if not replay else (
                {"error": replay["error"]} if "error" in replay else {
                    "total_pct": round(replay["total_return"] * 100.0, 4),
                    "bars": replay["bars"],
                    "end": replay["end"],
                }
            )
    print(json.dumps({
        "decision_boundary": result["decision_boundary"],
        "portfolios": experiment_portfolios,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
