"""Delayed public-archive replay for frozen Binance same-venue carry decisions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_portfolio_margin_carry import (
    ORDINARY_PM_COLLATERAL_RATES,
    aggregate_negative_balance_diagnostics,
    distribute_events_to_index,
    portfolio_margin_account_path,
)
from scripts.validate_binance_samevenue_carry import (
    fixed_quantity_step_returns,
    load_dividend_events,
    load_pair,
    load_split_events,
    merge_dividend_event_maps,
    trim_panel_to_funding_coverage,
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


def align_steps_for_margin_account(
    legs: dict[str, dict], union_index: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    """Align simultaneous legs to the union calendar without dropping cashflows.

    Price-like columns are forward-filled across missing candles while discrete
    flow columns are zero-filled. Funding settlements are already assigned by
    ``load_pair`` to the first available candle, so a missing candle in one leg
    must not erase another leg's settlement row or a daily interest assessment.
    """
    flow_columns = {
        "fund", "fund_event", "price_ret", "funding_ret", "dividend_ret",
        "dividend_cash_ret", "dividend_collateral_ret", "fee_cash_ret", "realized_cash_ret",
    }
    aligned = {}
    for base, state in legs.items():
        z = state["steps"].reindex(union_index)
        for column in z.columns:
            if column in flow_columns:
                z[column] = z[column].fillna(0.0)
            else:
                z[column] = z[column].ffill()
        aligned[base] = z
    return aligned


def exact_funding_cash_events(
    entry_panel: pd.DataFrame,
    funding: pd.DataFrame | None,
    entry_time: pd.Timestamp,
    perp_entry_price: float,
) -> pd.Series:
    """Funding cash per initial pair notional at exact settlement timestamps.

    Candle-grid cash is needed for price alignment, but wallet assessments follow
    the settlement clock. Funding is valued at the last available perpetual close
    strictly before its settlement boundary, matching the cash model used when
    the payment is later represented on the candle grid.
    """
    if funding is None or not len(funding) or "time" not in funding:
        return pd.Series(dtype=float)
    events = {}
    perp_qty = 1.0 / float(perp_entry_price)
    end = pd.Timestamp(entry_panel.index[-1])
    for ts_raw, rate in zip(funding.get("time", []), funding.get("funding_rate", [])):
        ts = pd.Timestamp(ts_raw)
        if ts <= pd.Timestamp(entry_time) or ts > end or pd.isna(rate):
            continue
        loc = int(entry_panel.index.searchsorted(ts, side="left")) - 1
        if loc < 0:
            continue
        boundary_price = float(entry_panel["perp"].iloc[loc])
        events[ts] = events.get(ts, 0.0) + float(rate) * perp_qty * boundary_price
    return pd.Series(events, dtype=float).sort_index()


def replay_static_portfolio(
    panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    decision: dict,
    dividend_events: dict[str, list[dict]],
    split_events: dict[str, list[dict]],
    roundtrip_cost_bps: float = ROUNDTRIP_COST_BPS,
    financing_annual_rate: float = FINANCING_ANNUAL_RATE,
    negative_balance_annual_rate: float = 0.035,
    funding_map: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Replay a frozen fixed-quantity portfolio once public archives become available."""
    details = {}
    entry_times = {}
    totals = {
        "price": 0.0,
        "funding": 0.0,
        "dividend": 0.0,
        "cost": 0.0,
        "financing": 0.0,
    }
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
    legs = {}
    for base, raw_weight in sorted(weights.items()):
        weight = float(raw_weight)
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
        cost = float(roundtrip_cost_bps) / 10_000.0 * abs(weight)
        elapsed_hours = z.index.to_series().diff().dt.total_seconds().fillna(3600.0) / 3600.0
        financing_step = -abs(weight) * float(financing_annual_rate) * elapsed_hours / (365.0 * 24.0)
        exact_funding = exact_funding_cash_events(
            entry_panel,
            (funding_map or {}).get(base),
            entry,
            float(reference["perp_open"]),
        )
        legs[base] = {
            "steps": z,
            "weight": weight,
            "cost": cost,
            "financing_step": financing_step,
            "exact_funding": exact_funding,
        }
        entry_times[base] = entry.isoformat()
    if unreplayed:
        return {"error": "incomplete frozen-portfolio replay", "unreplayed_symbols": sorted(unreplayed)}
    if not legs:
        return {}

    union_index = sorted(set().union(*(state["steps"].index for state in legs.values())))
    union_index = pd.DatetimeIndex(union_index)
    cash_union_index = union_index
    exact_cash_by_leg = {}
    for base, state in sorted(legs.items()):
        z = state["steps"]
        weight = float(state["weight"])
        nonfunding_cash = pd.Series(0.0, index=z.index)
        if "dividend_cash_ret" in z:
            nonfunding_cash = z["dividend_cash_ret"].fillna(0.0).cumsum()
        nonfunding_cash = nonfunding_cash * weight - float(state["cost"])
        exact_funding = state["exact_funding"] * weight
        if len(exact_funding):
            exact_funding = exact_funding.groupby(level=0).sum().sort_index().cumsum()
            cash_union_index = cash_union_index.union(exact_funding.index)
        exact_cash_by_leg[base] = (nonfunding_cash, exact_funding)
    cash_union_index = pd.DatetimeIndex(cash_union_index).sort_values()
    cash_paths = pd.DataFrame(index=cash_union_index)
    for base, (nonfunding_cash, exact_funding) in exact_cash_by_leg.items():
        nonfunding = nonfunding_cash.reindex(cash_union_index).ffill().fillna(0.0)
        funding_cash = exact_funding.reindex(cash_union_index).ffill().fillna(0.0) if len(exact_funding) else 0.0
        # The economic model conservatively charges the full round trip at
        # entry. Funding, however, is credited at exact settlement time even
        # when the candle needed for price reconstruction is missing.
        cash_paths[base] = nonfunding + funding_cash
    cash_weight = max(0.0, 1.0 - sum(abs(float(weight)) for weight in weights.values()))
    interest, negative_detail = aggregate_negative_balance_diagnostics(
        cash_paths,
        annual_interest_rate=negative_balance_annual_rate,
        cash_buffer=cash_weight,
        negative_threshold=0.0,
    )

    margin_output = {}
    simultaneous_entries = len(set(entry_times.values())) == 1
    if len(union_index) and simultaneous_entries:
        aligned = align_steps_for_margin_account(legs, union_index)
        margin_path = portfolio_margin_account_path(
            aligned,
            weights,
            collateral_rates={base: ORDINARY_PM_COLLATERAL_RATES.get(base, 0.50) for base in legs},
            mmr=0.05,
            cash_buffer=cash_weight,
            interest=interest,
            entry_costs={base: state["cost"] for base, state in legs.items()},
        )
        margin_output = {
            "min_unimmr": float(margin_path["unimmr"].min()),
            "end_unimmr": float(margin_path["unimmr"].iloc[-1]),
            "breach_105_count": int((margin_path["unimmr"] < 1.05).sum()),
            "min_adjusted_equity": float(margin_path["adjusted_equity"].min()),
            "mmr_scenario": 0.05,
        }
    elif not simultaneous_entries:
        margin_output = {"error": "positions do not share a simultaneous entry boundary"}

    portfolio = None
    for base, state in sorted(legs.items()):
        z = state["steps"]
        weight = float(state["weight"])
        cost = float(state["cost"])
        financing_step = state["financing_step"]
        step = (z["price_ret"] + z["funding_ret"] + z["dividend_ret"]).astype(float) * weight
        step.iloc[0] -= cost
        step = step + financing_step
        portfolio = step if portfolio is None else portfolio.add(step, fill_value=0.0)
        details[base] = {
            "weight": weight,
            "total_before_shared_negative_interest": float(step.sum()),
            "price": float(z["price_ret"].sum() * weight),
            "funding": float(z["funding_ret"].sum() * weight),
            "dividend": float(z["dividend_ret"].sum() * weight),
            "cost": -cost,
            "financing": float(financing_step.sum()),
        }
        for key in ["price", "funding", "dividend", "cost", "financing"]:
            totals[key] += details[base][key]
    if portfolio is None or not len(portfolio):
        return {}
    interest_step = distribute_events_to_index(interest, portfolio.index)
    portfolio = portfolio - interest_step
    negative_interest_pnl = -float(interest.sum())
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
        "pairs_total_before_shared_negative_interest": float(sum(x["total_before_shared_negative_interest"] for x in details.values())),
        "negative_balance_interest_pnl": negative_interest_pnl,
        "negative_balance_annual_rate": float(negative_balance_annual_rate),
        "negative_balance": negative_detail,
        "cash_weight": float(cash_weight),
        "portfolio_margin": margin_output,
        "pairs": details,
        "cost_model": (
            f"{float(roundtrip_cost_bps):.1f}bps conservative full round trip charged at entry plus constant financing/opportunity-cost drag, "
            "portfolio-level negative-USDT-balance interest, and approximate unified-margin diagnostics; "
            "unallocated cash is assumed to sit in the Portfolio-Margin account"
        ),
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
    funding_map = {}
    errors = {}
    for base in symbols:
        try:
            panel, funding = load_pair(root, base, split_events)
            funding_map[base] = funding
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
                panels, spec.get("weights", {}), item, dividend_events, split_events,
                funding_map=funding_map,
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
