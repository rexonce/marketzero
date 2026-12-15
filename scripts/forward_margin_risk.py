"""Forward isolated-margin risk replay for immutable Binance/Hyperliquid paper rows.

Research-only diagnostic: the long bStock leg is off-venue collateral and does
not automatically top up the Hyperliquid isolated short. Results are therefore
margin-liquidation risk measurements, not portfolio PnL adjustments.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.binance_hl_carry_paper import (
    BINANCE_HL_UNIVERSE,
    NET_CAPACITY_SHADOW_CONFIG,
    NET_MARGIN_HARDENED_SHADOW_CONFIG,
    FROZEN_BINANCE_HL_CONFIG,
    load_decisions,
    portfolio_recorded,
    portfolio_weights,
)
from scripts.validate_binance_funding_forecast import json_safe
from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin


def _record_perp_impact_context(rec: dict, base: str) -> float:
    row = (rec.get("liquidity", {}) or {}).get(base, {}) or {}
    if row.get("spot_complete") is not True or row.get("perp_complete") is not True:
        return float("nan")
    try:
        impact = float(row.get("perp_sell_cost_bps"))
    except (TypeError, ValueError):
        return float("nan")
    return impact if np.isfinite(impact) else float("nan")


def _record_leverage_context(rec: dict, base: str, portfolio: str) -> tuple[float, float]:
    meta = (rec.get("funding_forecasts", {}) or {}).get(base, {}) or {}
    try:
        max_leverage = float(meta.get("max_leverage") or float("nan"))
    except (TypeError, ValueError):
        max_leverage = float("nan")
    leverage = max_leverage
    if portfolio in {"net_capacity_shadow", "net_margin_hardened_shadow"}:
        config = NET_CAPACITY_SHADOW_CONFIG if portfolio == "net_capacity_shadow" else NET_MARGIN_HARDENED_SHADOW_CONFIG
        score = ((rec.get(portfolio, {}) or {}).get("scores", {}) or {}).get(base, {}) or {}
        try:
            recorded = float(score.get("assumed_leverage"))
        except (TypeError, ValueError):
            recorded = float("nan")
        if np.isfinite(recorded) and recorded >= 1.0:
            leverage = recorded
        elif np.isfinite(max_leverage):
            leverage = min(max_leverage, float(config["leverage_cap"]))
    return leverage, max_leverage


def decision_context_panel(
    decisions: list[dict], index: pd.DatetimeIndex, base: str, portfolio: str
) -> pd.DataFrame:
    """Causal weight/leverage context on exact candle-close execution boundaries.

    ``index`` contains candle-open times. Execution context must live on the
    corresponding close-time grid; otherwise a completed execution close is not
    representable until the next candle-open row happens to exist in cache.
    """
    close_index = index + pd.Timedelta(hours=1)
    weight = pd.Series(0.0, index=close_index)
    leverage = pd.Series(np.nan, index=close_index)
    max_leverage = pd.Series(np.nan, index=close_index)
    perp_impact = pd.Series(np.nan, index=close_index)
    lag = int(FROZEN_BINANCE_HL_CONFIG["execution_lag_bars"])
    rows = sorted(decisions, key=lambda rec: (pd.Timestamp(rec["decision_boundary"]), str(rec.get("ts") or "")))
    for rec in rows:
        boundary = pd.Timestamp(rec["decision_boundary"])
        observed_raw = rec.get("ts")
        if observed_raw:
            observed = pd.Timestamp(observed_raw)
            if observed.tzinfo is not None:
                observed = observed.tz_convert(None)
            loc = close_index.searchsorted(observed, side="right")
        else:
            loc = close_index.searchsorted(boundary, side="left") + lag
        if loc >= len(close_index):
            continue
        weight.iloc[loc:] = float(portfolio_weights(rec, portfolio).get(base, 0.0))
        lev, max_lev = _record_leverage_context(rec, base, portfolio)
        leverage.iloc[loc:] = lev
        max_leverage.iloc[loc:] = max_lev
        perp_impact.iloc[loc:] = _record_perp_impact_context(rec, base)
    return pd.DataFrame({
        "weight": weight,
        "leverage": leverage,
        "max_leverage": max_leverage,
        "perp_impact_bps": perp_impact,
    }, index=close_index)


def boundary_margin_panel(pair: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Convert candle-open rows into exact continuous close-time mark/funding rows."""
    if len(pair) < 2:
        return pd.DataFrame()
    close_times = pair.index + pd.Timedelta(hours=1)
    boundary_index = pd.date_range(close_times[0], close_times[-1], freq="h")
    close_series = pd.Series(pair["close"].to_numpy(dtype=float), index=close_times)
    closes = close_series.reindex(boundary_index)
    fund = funding.copy()
    fund["time"] = pd.to_datetime(fund["time"]).dt.floor("h")
    fund["funding_rate"] = pd.to_numeric(fund["funding_rate"], errors="coerce")
    rates = fund.groupby("time")["funding_rate"].sum(min_count=1).reindex(boundary_index)
    return pd.DataFrame({
        "close": closes.astype(float).to_numpy(),
        "funding_rate": rates.fillna(0.0).astype(float).to_numpy(),
        "funding_observed": rates.notna().astype(int).to_numpy(),
        "price_observed": closes.notna().astype(int).to_numpy(),
    }, index=boundary_index)


def margin_episodes(
    context: pd.DataFrame,
    boundary_index: pd.DatetimeIndex,
    price_observed: pd.Series | None = None,
) -> list[dict]:
    """Segment the causal desired path into fixed-quantity isolated episodes."""
    ctx = context.reindex(boundary_index, method="ffill")
    ctx["weight"] = ctx["weight"].fillna(0.0)
    if price_observed is not None:
        ctx["price_observed"] = price_observed.reindex(boundary_index).fillna(0).astype(int)
    else:
        ctx["price_observed"] = 1
    episodes = []
    active_weight = 0.0
    active = None
    for ts, row in ctx.iterrows():
        target = float(row["weight"]) if np.isfinite(float(row["weight"])) else 0.0
        if active_weight != 0.0 and target != active_weight and int(row["price_observed"]) == 1:
            active["end_time"] = ts
            episodes.append(active)
            active = None
            active_weight = 0.0
        if target != 0.0 and target != active_weight and int(row["price_observed"]) == 1:
            active = {
                "start_time": ts,
                "end_time": boundary_index[-1],
                "weight": target,
                "leverage": row["leverage"],
                "max_leverage": row["max_leverage"],
                "perp_impact_bps": row.get("perp_impact_bps", float("nan")),
            }
            active_weight = target
    if active is not None:
        episodes.append(active)
    return episodes


def load_forward_inputs(data_dir: Path, base: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    coin = BINANCE_HL_UNIVERSE[base]
    safe = coin.lower().replace(":", "_")
    spot = pd.read_csv(data_dir / "binance" / f"{base.lower()}_binance_1h.csv")
    spot["date"] = pd.to_datetime(pd.to_numeric(spot["open_time"]), unit="ms")
    spot = spot.set_index("date")
    perp = pd.read_csv(data_dir / "hl_candles" / f"{safe}_1h.csv")
    perp["date"] = pd.to_datetime(pd.to_numeric(perp["t"]), unit="ms")
    perp = perp.set_index("date")
    funding = pd.read_csv(data_dir / "hl_funding" / f"{safe}_funding.csv")
    idx = spot.index.intersection(perp.index)
    pair = pd.DataFrame({
        "close": pd.to_numeric(perp["c"].reindex(idx), errors="coerce"),
        "close_spot": pd.to_numeric(spot["close"].reindex(idx), errors="coerce"),
    }, index=idx).dropna()
    return pair, funding


def forward_margin_risk(decisions: list[dict], data_dir: Path, portfolio: str = "net_margin_hardened_shadow") -> dict:
    decisions = [rec for rec in decisions if portfolio_recorded(rec, portfolio)]
    if not decisions:
        return {}
    rows = {}
    episodes_out = []
    replay_symbols = sorted(set().union(*(set(portfolio_weights(rec, portfolio)) for rec in decisions)))
    for base in replay_symbols:
        if base not in BINANCE_HL_UNIVERSE:
            continue
        try:
            pair, funding = load_forward_inputs(data_dir, base)
        except Exception as exc:
            rows[base] = {"error": str(exc)[:200]}
            continue
        first_decision = min(pd.Timestamp(x["decision_boundary"]) for x in decisions)
        pair = pair[pair.index >= first_decision - pd.Timedelta(hours=1)]
        if len(pair) < 2:
            continue
        context = decision_context_panel(decisions, pair.index, base, portfolio)
        panel = boundary_margin_panel(pair, funding)
        episodes = margin_episodes(context, panel.index, panel["price_observed"])
        symbol_episodes = []
        for ep in episodes:
            leverage = float(ep.get("leverage", float("nan")))
            max_leverage = float(ep.get("max_leverage", float("nan")))
            if not np.isfinite(leverage) or not np.isfinite(max_leverage) or leverage < 1.0 or max_leverage < leverage:
                symbol_episodes.append({**ep, "error": "missing or invalid leverage context", "liquidated": None})
                continue
            sub = panel.loc[ep["start_time"]:ep["end_time"]]
            if len(sub) < 1:
                continue
            if int(sub["price_observed"].iloc[0]) == 0:
                symbol_episodes.append({**ep, "error": "entry boundary has no observed close price", "liquidated": None})
                continue
            try:
                perp_impact = float(ep.get("perp_impact_bps"))
            except (TypeError, ValueError):
                perp_impact = float("nan")
            impact_complete = np.isfinite(perp_impact)
            if not impact_complete:
                perp_impact = 0.0
            sim = simulate_isolated_short_margin(
                sub,
                leverage=leverage,
                max_leverage=max_leverage,
                taker_fee_bps=4.5 + perp_impact,
            )
            symbol_episodes.append({
                **ep,
                **sim,
                "episode_end_time": ep["end_time"],
                "impact_pricing_complete": impact_complete,
            })
        if symbol_episodes:
            rows[base] = {
                "episode_count": len(symbol_episodes),
                "min_margin_ratio": min(
                    (float(x["min_margin_ratio"]) for x in symbol_episodes if x.get("min_margin_ratio") is not None),
                    default=None,
                ),
                "liquidated_count": sum(1 for x in symbol_episodes if x.get("liquidated") is True),
                "censored_episode_count": sum(1 for x in symbol_episodes if x.get("liquidated") is None),
                "episodes": symbol_episodes,
            }
            episodes_out.extend({"symbol": base, **x} for x in symbol_episodes)
    if not rows:
        return {}
    ratios = [float(x["min_margin_ratio"]) for x in episodes_out if x.get("min_margin_ratio") is not None]
    return {
        "portfolio": portfolio,
        "episode_count": len(episodes_out),
        "liquidated_count": sum(1 for x in episodes_out if x.get("liquidated") is True),
        "censored_episode_count": sum(1 for x in episodes_out if x.get("liquidated") is None),
        "min_margin_ratio": min(ratios) if ratios else None,
        "symbols": rows,
        "caveat": "isolated short-perp margin replay using hourly closes as oracle proxies and exact archived funding; excludes margin tiers, liquidation penalties/recovery, oracle/mark divergence, discovery-bound reference state and liquidation pauses, backstop liquidation transfer terms, ADL, corporate-action rebasing, transfer latency, and automatic top-up",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default="artifacts/binance_hl_carry_paper/binance_hl_carry_decisions.jsonl")
    ap.add_argument("--cache", default="artifacts/binance_hl_carry_paper/cache")
    ap.add_argument("--portfolio", default="net_margin_hardened_shadow")
    ap.add_argument("--out", default="artifacts/research_loop/forward_margin_risk.json")
    args = ap.parse_args()
    result = forward_margin_risk(load_decisions(Path(args.decisions)), Path(args.cache), args.portfolio)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe(result), indent=2))
    print(json.dumps({"wrote": str(out), "episodes": result.get("episode_count", 0), "liquidated": result.get("liquidated_count", 0)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
