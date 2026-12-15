"""Forward paper tracker for xstock spot/equity-perp funding-basis carry.

Research-only prospective experiment. It records immutable causal target weights,
live funding forecasts, and two-leg displayed-book entry costs. Positive funding
uses position +w: long xstock spot and short the matching USDT perpetual.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.config import Config
from marketzero.okx_data import (
    estimate_book_cost,
    fetch_all_corporate_actions,
    corporate_actions_for_symbol,
    fetch_funding_rate_snapshot,
    fetch_order_book_inst,
    fetch_position_tiers,
    fetch_discount_rate_schedule,
    fetch_swap_instrument,
    select_numeric_tier,
    swap_inst_id,
    update_okx_funding_cache,
    update_okx_klines_cache,
    update_xstock_klines_cache,
    xstock_inst_id,
)
from scripts.validate_xstock_basis_carry import replay_fixed_quantity_basis_carry

# Fixed ex ante liquid-xstock pilot universe after the first historical screen.
# This is not a claim that these are the best future opportunities; fixing the
# universe prevents quiet post hoc universe selection in the forward experiment.
XSTOCK_BASIS_UNIVERSE = [
    "AMDUSDT", "CRCLUSDT", "GOOGLUSDT", "INTCUSDT", "LITEUSDT", "MRVLUSDT",
    "MSTRUSDT", "MUUSDT", "NVDAUSDT", "QQQUSDT", "SKHYUSDT", "SNDKUSDT",
    "SOXLUSDT", "SOXSUSDT", "SPCXUSDT", "SPYUSDT", "TSLAUSDT",
]

FROZEN_XSTOCK_BASIS_CONFIG = {
    "funding_events": 18,
    "min_funding_events": 12,
    "selection_funding_events": 270,
    "min_selection_funding_events": 270,
    "freeze_after_initial_selection": True,
    "max_active_pairs": 8,
    "exit_trailing_funding": -0.0002,
    "paper_equity_usdt": 100000.0,
    "spot_cost_bps": 35.0,
    "perp_cost_bps": 5.0,
    "freshness_seconds": 5400,
    "execution_lag_bars": 1,
    "validation_note": "small-capacity research-only hedge pilot; capital, borrow, dividends, counterparty risk, and forecast accuracy remain unresolved",
}

LIQUIDITY_SHADOW_CONFIG = {
    "max_entry_two_leg_impact_bps": 25.0,
    "candidate_count": 12,
    "target_weight": 1.0 / 8.0,
}


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "xstock_basis_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "xstock_basis_status.json"


def load_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def trailing_settled_funding_mean(funding: pd.DataFrame, boundary: pd.Timestamp,
                                  *, events: int, min_events: int) -> float:
    """Mean of realized funding events known at `boundary`; NaN when insufficient."""
    x = funding[pd.to_datetime(funding["calc_time"]) <= boundary]["last_funding_rate"]
    x = pd.to_numeric(x, errors="coerce").dropna().tail(int(events))
    if len(x) < int(min_events):
        return float("nan")
    return float(x.mean())


def load_pair_caches(base: str, data_dir: Path, start: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    perp = update_okx_klines_cache(
        base, data_dir / "klines", bar="4H", adjust="forward", start=start
    )
    spot = update_xstock_klines_cache(
        base, data_dir / "klines", bar="4H", adjust="forward", start=start
    )
    return perp, spot


def frozen_selection_model_compatible(previous_model: dict | None, current_model: dict) -> bool:
    """Whether saved weights were produced by the current frozen-selection configuration."""
    if not previous_model:
        return False
    keys = (
        "selection_funding_events", "min_selection_funding_events",
        "max_active_pairs", "freeze_after_initial_selection",
    )
    return all(previous_model.get(k) == current_model.get(k) for k in keys)


def select_basis_targets(trailing: dict[str, float], max_active: int,
                         previous_weights: dict[str, float] | None = None,
                         exit_threshold: float = -0.0002,
                         freeze_existing: bool = False) -> dict[str, float]:
    """Equal-risk carry targets with wide negative-exit hysteresis.

    Positive trailing funding enters. Once active, a pair remains active unless
    trailing funding is negative enough to justify paying two-leg transaction
    costs; this avoids burning the small structural carry through churn.
    """
    previous_weights = previous_weights or {}
    if freeze_existing and any(float(v) != 0.0 for v in previous_weights.values()):
        return {k: float(v) for k, v in previous_weights.items() if float(v) != 0.0}
    eligible = {}
    for base, value in trailing.items():
        if not np.isfinite(value):
            continue
        was_active = float(previous_weights.get(base, 0.0)) != 0.0
        if value > 0.0 or (was_active and value >= float(exit_threshold)):
            eligible[base] = float(value)
    chosen = sorted(eligible, key=eligible.get, reverse=True)[: int(max_active)]
    if not chosen:
        return {}
    weight = 1.0 / float(max_active)
    return {k: weight for k in chosen}


def select_liquidity_aware_shadow_targets(
    selection_trailing: dict[str, float],
    liquidity: dict[str, dict],
    max_active: int,
    max_impact_bps: float = 25.0,
) -> dict[str, float]:
    """Ex ante shadow selection requiring complete displayed books and bounded impact."""
    eligible = {}
    for base, value in selection_trailing.items():
        row = liquidity.get(base) or {}
        if not np.isfinite(value) or value <= 0.0 or row.get("error"):
            continue
        if not (row.get("spot_complete") and row.get("perp_complete")):
            continue
        impact = row.get("entry_two_leg_cost_bps")
        if impact is None or not np.isfinite(float(impact)) or float(impact) > float(max_impact_bps):
            continue
        eligible[base] = float(value)
    chosen = sorted(eligible, key=eligible.get, reverse=True)[: int(max_active)]
    if not chosen:
        return {}
    weight = 1.0 / float(max_active)
    return {base: weight for base in chosen}


def entry_liquidity_snapshot(base: str, target_notional: float) -> dict:
    spot_book = fetch_order_book_inst(xstock_inst_id(base), depth=20)
    perp_book = fetch_order_book_inst(swap_inst_id(base), depth=20)
    ct_val = float(fetch_swap_instrument(base).get("ctVal") or 1.0)
    spot_buy = estimate_book_cost(spot_book, "buy", target_notional, 1.0)
    perp_sell = estimate_book_cost(perp_book, "sell", target_notional, ct_val)
    perp_qty = target_notional / max(float(perp_sell.get("mid") or 0.0) * ct_val, 1e-12)
    xstock_qty = target_notional / max(float(spot_buy.get("mid") or 0.0), 1e-12)
    margin_tier = {}
    collateral = {}
    collateral_tier = {}
    capital_errors = {}
    try:
        margin_tier = select_numeric_tier(fetch_position_tiers(base, "cross"), perp_qty)
    except Exception as exc:  # noqa: BLE001 - never discard already measured book costs
        capital_errors["perp_margin_tier"] = str(exc)[:200]
    try:
        collateral = fetch_discount_rate_schedule(xstock_inst_id(base).split("-")[0])
        collateral_tier = select_numeric_tier(collateral.get("details", []), xstock_qty)
    except Exception as exc:  # noqa: BLE001 - never discard already measured book costs
        capital_errors["xstock_collateral"] = str(exc)[:200]
    return {
        "target_notional": float(target_notional),
        "spot_mid": spot_buy.get("mid"),
        "perp_mid": perp_sell.get("mid"),
        "spot_buy_cost_bps": spot_buy.get("cost_bps"),
        "perp_sell_cost_bps": perp_sell.get("cost_bps"),
        "spot_spread_bps": spot_buy.get("spread_bps"),
        "perp_spread_bps": perp_sell.get("spread_bps"),
        "entry_two_leg_cost_bps": float(spot_buy.get("cost_bps", 0.0) + perp_sell.get("cost_bps", 0.0)),
        "spot_complete": bool(spot_buy.get("complete")),
        "perp_complete": bool(perp_sell.get("complete")),
        "spot_unfilled_notional": float(spot_buy.get("unfilled_notional", 0.0)),
        "perp_unfilled_notional": float(perp_sell.get("unfilled_notional", 0.0)),
        "perp_margin_tier": margin_tier,
        "xstock_collateral_tier": collateral_tier,
        "xstock_collateral_restricted": collateral.get("collateralRestrict"),
        "capital_errors": capital_errors or None,
    }


def desired_panel_from_decisions(decisions: list[dict], index: pd.DatetimeIndex, base: str) -> pd.Series:
    out = pd.Series(0.0, index=index)
    rows = []
    for rec in decisions:
        weights = rec.get("weights", {})
        rows.append((pd.Timestamp(rec["decision_boundary"]), float(weights.get(base, 0.0))))
    rows.sort()
    for boundary, weight in rows:
        loc = index.searchsorted(boundary, side="left")
        # Bar-close decisions are only knowable after that close. At candle
        # granularity the first non-backdated fill is the next boundary.
        fill_loc = loc + 1
        if fill_loc < len(out):
            out.iloc[fill_loc:] = weight
    return out


def replay_forward_basis(decisions: list[dict], data_dir: Path) -> dict:
    if not decisions:
        return {}
    first = min(pd.Timestamp(x["decision_boundary"]) for x in decisions) - pd.Timedelta(hours=4)
    portfolio = None
    total_gross = None
    total_price_pnl = 0.0
    total_funding_pnl = 0.0
    total_cost_pnl = 0.0
    total_dividend_pnl = 0.0
    for base in decisions[-1].get("weights", {}):
        try:
            perp = pd.read_csv(
                data_dir / "klines" / f"{base.lower()}_4h_forward.csv", index_col=0, parse_dates=True
            )
            spot = pd.read_csv(
                data_dir / "klines" / f"x{base.lower()}_4h_forward.csv", index_col=0, parse_dates=True
            )
        except OSError:
            continue
        pair = perp[["close"]].join(spot[["close"]], rsuffix="_spot", how="inner").dropna()
        pair = pair[pair.index >= first]
        if len(pair) < 3:
            continue
        pair["funding"] = 0.0
        try:
            funding = pd.read_csv(data_dir / "funding" / f"{base.lower()}_funding.csv", parse_dates=["calc_time"])
            funding = funding.set_index("calc_time")["last_funding_rate"]
            from scripts.validate_xstock_basis_carry import align_funding_to_candle_grid
            pair["funding"] = align_funding_to_candle_grid(funding, pair.index)
        except OSError:
            pass
        desired = desired_panel_from_decisions(decisions, pair.index, base)
        res = replay_fixed_quantity_basis_carry(
            pair, desired,
            cost_bps_per_leg=None,
            spot_cost_bps=float(FROZEN_XSTOCK_BASIS_CONFIG["spot_cost_bps"]),
            perp_cost_bps=float(FROZEN_XSTOCK_BASIS_CONFIG["perp_cost_bps"]),
            return_series=True,
        )
        total_price_pnl += float(res.get("price_pnl", 0.0))
        total_funding_pnl += float(res.get("funding_pnl", 0.0))
        total_cost_pnl += float(res.get("cost_pnl", 0.0))
        total_dividend_pnl += float(res.get("dividend_pnl", 0.0))
        step = res["step_pnl"]
        portfolio = step if portfolio is None else portfolio.add(step, fill_value=0.0)
        total_gross = desired.abs() if total_gross is None else total_gross.add(desired.abs(), fill_value=0.0)
    if portfolio is None:
        return {}
    equity = 1.0 + portfolio.cumsum()
    dd = float((equity.cummax() - equity).max())
    std = float(portfolio.std())
    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "sharpe": float(portfolio.mean() / std * np.sqrt(2190.0)) if std > 1e-12 else 0.0,
        "max_drawdown": dd,
        "mean_gross_pair_notional": float(total_gross.mean()) if total_gross is not None else 0.0,
        "bars": int(len(portfolio)),
        "price_pnl": float(total_price_pnl),
        "funding_pnl": float(total_funding_pnl),
        "cost_pnl": float(total_cost_pnl),
        "dividend_pnl": float(total_dividend_pnl),
    }


def paper_cycle(cfg: Config, out_dir: Path, verbose: bool = True) -> dict:
    data_dir = out_dir / "okx_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    decisions = load_decisions(_decisions_path(out_dir))
    first_start = None
    if decisions:
        first_start = str(pd.Timestamp(decisions[0]["decision_boundary"]) - pd.Timedelta(days=2))

    pair_rows = {}
    errors = {}
    for base in XSTOCK_BASIS_UNIVERSE:
        try:
            perp, spot = load_pair_caches(base, data_dir, start=first_start)
            common = perp[["close"]].join(spot[["close"]], rsuffix="_spot", how="inner").dropna()
            if len(common):
                pair_rows[base] = common
        except Exception as exc:
            errors[base] = str(exc)[:200]
    if not pair_rows:
        status = {"error": "no xstock pair candles", "errors": errors}
        _status_path(out_dir).write_text(json.dumps(status, indent=2))
        return status

    latest_open = min(v.index[-1] for v in pair_rows.values())
    boundary = pd.Timestamp(latest_open) + pd.Timedelta(hours=4)
    complete = sorted(
        base for base, df in pair_rows.items() if latest_open in df.index
    )
    age = datetime.now(timezone.utc).replace(tzinfo=None) - boundary
    fresh = age.total_seconds() <= float(FROZEN_XSTOCK_BASIS_CONFIG["freshness_seconds"])
    decision_key = boundary.isoformat()
    have = any(x.get("decision_boundary") == decision_key for x in decisions)

    trailing = {}
    selection_trailing = {}
    forecasts = {}
    if fresh and not have:
        corporate_actions_error = None
        try:
            all_corporate_actions = fetch_all_corporate_actions()
        except Exception as exc:
            all_corporate_actions = []
            corporate_actions_error = str(exc)[:200]
            errors["corporate_actions"] = corporate_actions_error
        for base in complete:
            try:
                funding = update_okx_funding_cache(
                    base, data_dir / "funding",
                    min_events=int(FROZEN_XSTOCK_BASIS_CONFIG["min_selection_funding_events"]),
                    backfill_start=boundary - pd.Timedelta(days=100),
                )
                trailing[base] = trailing_settled_funding_mean(
                    funding, boundary,
                    events=int(FROZEN_XSTOCK_BASIS_CONFIG["funding_events"]),
                    min_events=int(FROZEN_XSTOCK_BASIS_CONFIG["min_funding_events"]),
                )
                selection_trailing[base] = trailing_settled_funding_mean(
                    funding, boundary,
                    events=int(FROZEN_XSTOCK_BASIS_CONFIG["selection_funding_events"]),
                    min_events=int(FROZEN_XSTOCK_BASIS_CONFIG["min_selection_funding_events"]),
                )
            except Exception as exc:
                errors[base] = str(exc)[:200]
                trailing[base] = float("nan")
                continue
            try:
                snap = fetch_funding_rate_snapshot(base)
                forecasts[base] = {
                    "forecast_funding_rate": None if snap.get("fundingRate") in (None, "") else float(snap["fundingRate"]),
                    "funding_time": snap.get("fundingTime"),
                    "settled_funding_rate": None if snap.get("settFundingRate") in (None, "") else float(snap["settFundingRate"]),
                    "settlement_state": snap.get("settState"),
                }
            except Exception as exc:
                errors[f"{base}:forecast"] = str(exc)[:200]
                forecasts[base] = {"error": str(exc)[:200]}
        corporate_actions = {
            base: corporate_actions_for_symbol(base, all_corporate_actions)
            for base in complete
        } if corporate_actions_error is None else {}
        previous_weights = decisions[-1].get("weights", {}) if decisions else {}
        freeze_ok = frozen_selection_model_compatible(
            decisions[-1].get("model", {}) if decisions else {},
            FROZEN_XSTOCK_BASIS_CONFIG,
        )
        if not freeze_ok:
            previous_weights = {}
        targets = select_basis_targets(
            selection_trailing, int(FROZEN_XSTOCK_BASIS_CONFIG["max_active_pairs"]),
            previous_weights=previous_weights,
            exit_threshold=float(FROZEN_XSTOCK_BASIS_CONFIG["exit_trailing_funding"]),
            freeze_existing=bool(FROZEN_XSTOCK_BASIS_CONFIG["freeze_after_initial_selection"]) and freeze_ok,
        )
        weights = {base: float(targets.get(base, 0.0)) for base in XSTOCK_BASIS_UNIVERSE}
        liquidity = {}
        paper_equity = float(FROZEN_XSTOCK_BASIS_CONFIG["paper_equity_usdt"])
        shadow_candidates = sorted(
            (base for base, value in selection_trailing.items() if np.isfinite(value) and value > 0.0),
            key=lambda base: selection_trailing[base], reverse=True,
        )[: int(LIQUIDITY_SHADOW_CONFIG["candidate_count"])]
        for base in sorted(set(shadow_candidates) | {base for base, weight in targets.items() if weight > 0.0}):
            try:
                liquidity[base] = entry_liquidity_snapshot(
                    base, paper_equity * float(LIQUIDITY_SHADOW_CONFIG["target_weight"])
                )
            except Exception as exc:
                liquidity[base] = {"error": str(exc)[:200]}
        liquidity_shadow_targets = select_liquidity_aware_shadow_targets(
            selection_trailing, liquidity,
            int(FROZEN_XSTOCK_BASIS_CONFIG["max_active_pairs"]),
            max_impact_bps=float(LIQUIDITY_SHADOW_CONFIG["max_entry_two_leg_impact_bps"]),
        )
        rec = {
            "decision_boundary": decision_key,
            "latest_candle_open": str(latest_open),
            "exchange": "OKX",
            "instrument_type": "long tokenized-stock spot / short equity perpetual hedge",
            "signal_source": "static long-window realized OKX funding selection plus ex ante live funding forecasts",
            "universe": list(XSTOCK_BASIS_UNIVERSE),
            "complete_pairs": complete,
            "weights": weights,
            "trailing_funding": {k: None if not np.isfinite(v) else float(v) for k, v in trailing.items()},
            "selection_trailing_funding": {k: None if not np.isfinite(v) else float(v) for k, v in selection_trailing.items()},
            "funding_forecasts": forecasts,
            "corporate_actions": corporate_actions,
            "corporate_actions_error": corporate_actions_error,
            "liquidity": liquidity,
            "liquidity_shadow": {
                "config": dict(LIQUIDITY_SHADOW_CONFIG),
                "weights": {base: float(liquidity_shadow_targets.get(base, 0.0)) for base in XSTOCK_BASIS_UNIVERSE},
                "caveat": "ex ante shadow only; not used for the frozen v1 paper position",
            },
            "model": dict(FROZEN_XSTOCK_BASIS_CONFIG),
            "validation_passed": False,
            "research_only": True,
            "caveat": "small-capacity prospective falsification only; not live-trading authorization",
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        decisions.append(rec)
        _decisions_path(out_dir).parent.mkdir(parents=True, exist_ok=True)
        with _decisions_path(out_dir).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if verbose:
            print(f"new xstock basis decision @ {decision_key}: active={sum(1 for x in weights.values() if x != 0)}")

    replay = replay_forward_basis(decisions, data_dir) if decisions else {}
    status = {
        "as_of": decision_key,
        "data_fresh": bool(fresh),
        "n_decisions": len(decisions),
        "complete_pair_count": len(complete),
        "complete_pairs": complete,
        "errors": errors,
        "forward_replay": replay,
        "validation_passed": False,
        "research_only": True,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    _status_path(out_dir).write_text(json.dumps(status, indent=2))
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--out-dir", default="artifacts/xstock_basis_paper")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=float, default=300.0)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    while True:
        try:
            status = paper_cycle(cfg, out_dir)
            print(json.dumps({"status": "ok", "as_of": status.get("as_of"), "fresh": status.get("data_fresh")}))
        except Exception as exc:
            print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        if not args.loop:
            break
        time.sleep(max(5.0, float(args.sleep_secs)))


if __name__ == "__main__":
    main()
