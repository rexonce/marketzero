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


def load_hl_mark_snapshots(path: Path, coin: str) -> pd.DataFrame:
    """Load forward-recorded Hyperliquid oracle/mark snapshots for one xyz coin."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["oracle_price", "mark_price"])
    rows = []
    with Path(path).open() as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                ts = pd.Timestamp(rec["ts"])
                if ts.tzinfo is not None:
                    ts = ts.tz_convert(None)
            except Exception:
                continue
            for asset in rec.get("assets", []) or []:
                if asset.get("hl_coin") != coin:
                    continue
                try:
                    rows.append({
                        "ts": ts,
                        "oracle_price": float(asset.get("hl_oracle")),
                        "mark_price": float(asset.get("hl_mark")),
                    })
                except (TypeError, ValueError):
                    continue
    if not rows:
        return pd.DataFrame(columns=["oracle_price", "mark_price"])
    return pd.DataFrame(rows).drop_duplicates("ts").sort_values("ts").set_index("ts")


def boundary_margin_panel(
    pair: pd.DataFrame,
    funding: pd.DataFrame,
    mark_snapshots: pd.DataFrame | None = None,
    *,
    max_snapshot_lag_seconds: float = 330.0,
) -> pd.DataFrame:
    """Convert candle-open rows into exact continuous close-time mark/funding rows.

    Candle closes remain the execution-price proxy, while forward-recorded
    oracle/mark snapshots replace them for margining when a causally monitorable
    snapshot arrives within ``max_snapshot_lag_seconds`` after the boundary.
    """
    if len(pair) < 2:
        return pd.DataFrame()
    close_times = pair.index + pd.Timedelta(hours=1)
    boundary_index = pd.date_range(close_times[0], close_times[-1], freq="h")
    close_series = pd.Series(pair["close"].to_numpy(dtype=float), index=close_times)
    closes = close_series.reindex(boundary_index)
    mark = closes.copy()
    funding_price = closes.copy()
    snapshot_lag = pd.Series(np.nan, index=boundary_index)
    snapshot_used = pd.Series(0, index=boundary_index, dtype=int)
    if mark_snapshots is not None and len(mark_snapshots):
        snap = mark_snapshots.sort_index()
        times = snap.index
        for pos, boundary in enumerate(boundary_index):
            loc = times.searchsorted(boundary, side="left")
            if loc >= len(times):
                continue
            lag = (times[loc] - boundary).total_seconds()
            if lag <= float(max_snapshot_lag_seconds):
                row = snap.iloc[loc]
                if np.isfinite(float(row["mark_price"])) and np.isfinite(float(row["oracle_price"])):
                    mark.iloc[pos] = float(row["mark_price"])
                    funding_price.iloc[pos] = float(row["oracle_price"])
                    snapshot_lag.iloc[pos] = lag
                    snapshot_used.iloc[pos] = 1
    fund = funding.copy()
    fund["time"] = pd.to_datetime(fund["time"]).dt.floor("h")
    fund["funding_rate"] = pd.to_numeric(fund["funding_rate"], errors="coerce")
    rates = fund.groupby("time")["funding_rate"].sum(min_count=1).reindex(boundary_index)
    return pd.DataFrame({
        "close": mark.astype(float).to_numpy(),
        "execution_price": closes.astype(float).to_numpy(),
        "funding_price": funding_price.astype(float).to_numpy(),
        "snapshot_lag_seconds": snapshot_lag.astype(float).to_numpy(),
        "mark_snapshot_used": snapshot_used.astype(int).to_numpy(),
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
            active["open_ended"] = False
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
                "open_ended": True,
            }
            active_weight = target
    if active is not None:
        episodes.append(active)
    return episodes




def load_symbol_margin_contexts(
    decisions: list[dict], data_dir: Path, portfolio: str, snapshot_path: Path | None = None
) -> dict[str, dict]:
    """Load per-symbol causal contexts, boundary panels, and fixed-quantity episodes."""
    out = {}
    replay_symbols = sorted(set().union(*(set(portfolio_weights(rec, portfolio)) for rec in decisions)))
    first_decision = min(pd.Timestamp(x["decision_boundary"]) for x in decisions)
    for base in replay_symbols:
        if base not in BINANCE_HL_UNIVERSE:
            continue
        try:
            pair, funding = load_forward_inputs(data_dir, base)
        except Exception:
            continue
        pair = pair[pair.index >= first_decision - pd.Timedelta(hours=1)]
        if len(pair) < 1:
            continue
        context = decision_context_panel(decisions, pair.index, base, portfolio)
        coin = BINANCE_HL_UNIVERSE[base]
        snapshots = load_hl_mark_snapshots(snapshot_path, coin) if snapshot_path is not None else None
        panel = boundary_margin_panel(pair, funding, snapshots)
        episodes = margin_episodes(context, panel.index, panel["price_observed"])
        out[base] = {"pair": pair, "panel": panel, "context": context, "episodes": episodes}
    return out


def _episode_cross_fields(ep: dict, entry_price: float) -> dict:
    weight = float(ep.get("weight", 0.0))
    leverage = float(ep.get("leverage", float("nan")))
    max_leverage = float(ep.get("max_leverage", float("nan")))
    if weight <= 0.0 or entry_price <= 0.0 or not np.isfinite(leverage) or not np.isfinite(max_leverage):
        raise ValueError("invalid cross-margin episode leverage or weight")
    try:
        perp_impact = float(ep.get("perp_impact_bps"))
    except (TypeError, ValueError):
        perp_impact = float("nan")
    if not np.isfinite(perp_impact):
        perp_impact = 0.0
    quantity = weight / entry_price
    return {
        **ep,
        "entry_price": float(entry_price),
        "quantity": quantity,
        "maintenance_rate": 0.5 / max_leverage,
        "initial_margin_rate": 1.0 / leverage,
        "entry_fee": weight * (4.5 + perp_impact) / 10_000.0,
    }


def simulate_cross_margin_account(
    symbol_contexts: dict[str, dict], *, collateral_policy: str = "capital_efficient"
) -> dict:
    """Replay shared-cross-margin liquidation risk for fixed-quantity short episodes.

    Notional is normalized by paper equity, so ratios are scale invariant. The
    capital-efficient policy uses existing cross collateral first, deposits only
    the ex post margin deficit needed for new positions, and withdraws equity
    above Hyperliquid's transfer requirement after each boundary. The
    full-retention policy never withdraws collateral; comparing the two bounds
    shows how much of the apparent safety is an artifact of idle margin.
    """
    if collateral_policy not in {"capital_efficient", "full_retention"}:
        raise ValueError("unknown collateral policy")
    episodes = []
    for symbol, data in sorted(symbol_contexts.items()):
        panel = data["panel"]
        for ep in data["episodes"]:
            if ep["start_time"] not in panel.index:
                continue
            entry = panel.loc[ep["start_time"]]
            if int(entry["price_observed"]) != 1:
                continue
            try:
                execution_price = float(entry["execution_price"]) if "execution_price" in entry else float(entry["close"])
                episodes.append({"symbol": symbol, **_episode_cross_fields(ep, execution_price)})
            except ValueError:
                continue
    if not episodes:
        return {}

    start = min(ep["start_time"] for ep in episodes)
    end = max(ep["end_time"] for ep in episodes)
    timeline = sorted({ts for data in symbol_contexts.values() for ts in data["panel"].index if start <= ts <= end})
    if not timeline:
        return {}

    active: list[dict] = []
    cash = 0.0
    deposits = 0.0
    withdrawals = 0.0
    min_ratio = float("inf")
    min_backstop_ratio = float("inf")
    liquidated = False
    backstop_triggered = False
    liquidation_time = None
    censor_time = None
    censor_reason = None
    measured_end = None

    def account_values(price_rows: dict[str, pd.Series]) -> tuple[float, float, float, float]:
        unrealized = sum(ep["quantity"] * (ep["entry_price"] - float(price_rows[ep["symbol"]]["close"])) for ep in active)
        notional = sum(ep["quantity"] * float(price_rows[ep["symbol"]]["close"]) for ep in active)
        maintenance = sum(ep["maintenance_rate"] * ep["quantity"] * float(price_rows[ep["symbol"]]["close"]) for ep in active)
        equity = cash + unrealized
        return equity, maintenance, notional, unrealized

    for ts in timeline:
        if liquidated or censor_time is not None:
            break
        current_symbols = {ep["symbol"] for ep in active}
        current_symbols.update(ep["symbol"] for ep in episodes if ep["start_time"] == ts or ep["end_time"] == ts)
        price_rows = {}
        missing_price = False
        missing_funding = False
        funding_symbols = {ep["symbol"] for ep in active if ep["start_time"] < ts <= ep["end_time"]}
        for symbol in current_symbols:
            panel = symbol_contexts[symbol]["panel"]
            if ts not in panel.index:
                missing_price = True
                continue
            row = panel.loc[ts]
            price_rows[symbol] = row
            if int(row["price_observed"]) != 1:
                missing_price = True
            if symbol in funding_symbols and int(row["funding_observed"]) != 1:
                missing_funding = True
        # Funding at the first boundary belongs to the prior holder, so entries
        # below intentionally receive it only after their start timestamp.
        if active and (missing_price or missing_funding):
            censor_time = ts
            censor_reason = "missing_price" if missing_price else "missing_funding"
            break

        for ep in list(active):
            if ep["start_time"] < ts <= ep["end_time"]:
                row = price_rows[ep["symbol"]]
                funding_price = float(row["funding_price"]) if "funding_price" in row else float(row["close"])
                cash += ep["quantity"] * funding_price * float(row["funding_rate"])

        # Close episodes after their final settlement at this boundary. The
        # replay is close-to-close, so a causal close-time exit is applied
        # before the same boundary's liquidation check; post-close mark movement
        # must not liquidate a position the portfolio no longer holds.
        for ep in list(active):
            if ep["end_time"] == ts and not ep.get("open_ended", False):
                row = price_rows[ep["symbol"]]
                exit_price = float(row["execution_price"]) if "execution_price" in row else float(row["close"])
                cash += ep["quantity"] * (ep["entry_price"] - exit_price)
                active.remove(ep)

        if active:
            equity, maintenance, _, _ = account_values(price_rows)
            if maintenance > 0.0:
                ratio = equity / maintenance
                min_ratio = min(min_ratio, float(ratio))
                min_backstop_ratio = min(min_backstop_ratio, float(equity / (maintenance * 2.0 / 3.0)))
                if equity <= maintenance * 2.0 / 3.0:
                    backstop_triggered = True
                if equity <= maintenance:
                    liquidated = True
                    liquidation_time = ts
                    measured_end = ts
                    break

        # Open episodes, subtract entry fees, and deposit only the collateral
        # deficit required after existing cross collateral is netted. Deposits
        # are entry-time financing only: losses later in the episode do not
        # automatically top up the account.
        entered = False
        for ep in episodes:
            if ep["start_time"] != ts:
                continue
            cash -= float(ep["entry_fee"])
            active.append(ep)
            entered = True
        if active:
            equity, maintenance, notional, _ = account_values(price_rows)
            if entered:
                initial_required = sum(
                    ep["initial_margin_rate"] * ep["quantity"] * float(price_rows[ep["symbol"]]["close"])
                    for ep in active
                )
                transfer_required = max(initial_required, 0.1 * notional)
                deficit = transfer_required - equity
                if deficit > 0.0:
                    cash += deficit
                    deposits += deficit
                equity, maintenance, notional, _ = account_values(price_rows)
            if collateral_policy == "capital_efficient":
                initial_required = sum(
                    ep["initial_margin_rate"] * ep["quantity"] * float(price_rows[ep["symbol"]]["close"])
                    for ep in active
                )
                transfer_required = max(initial_required, 0.1 * notional)
                excess = equity - transfer_required
                withdrawal = max(0.0, excess)
                if withdrawal > 0.0:
                    cash -= withdrawal
                    withdrawals += withdrawal
                equity, maintenance, notional, _ = account_values(price_rows)
            if maintenance > 0.0:
                ratio = equity / maintenance
                min_ratio = min(min_ratio, float(ratio))
                min_backstop_ratio = min(min_backstop_ratio, float(equity / (maintenance * 2.0 / 3.0)))
                if equity <= maintenance * 2.0 / 3.0:
                    backstop_triggered = True
                if equity <= maintenance:
                    liquidated = True
                    liquidation_time = ts
                    measured_end = ts
                    break
        measured_end = ts

    if liquidated:
        verdict = True
    elif censor_time is not None:
        verdict = None
    else:
        verdict = False
    return {
        "collateral_policy": collateral_policy,
        "episode_count": len(episodes),
        "liquidated": verdict,
        "backstop_triggered": bool(backstop_triggered),
        "liquidation_time": liquidation_time,
        "coverage_censored": censor_time is not None,
        "censor_time": censor_time,
        "censor_reason": censor_reason,
        "min_margin_ratio": None if min_ratio == float("inf") else float(min_ratio),
        "min_backstop_ratio": None if min_backstop_ratio == float("inf") else float(min_backstop_ratio),
        "external_margin_deposited_per_paper_equity": float(deposits),
        "margin_withdrawn_per_paper_equity": float(withdrawals),
        "cash_end_per_paper_equity": float(cash),
        "start_time": start,
        "end_time": measured_end,
        "sample_end_time": end,
        "episodes": episodes,
    }


def forward_cross_margin_risk(
    decisions: list[dict], data_dir: Path, portfolio: str = "net_margin_hardened_shadow", snapshot_path: Path | None = None
) -> dict:
    """Portfolio-level cross-margin replay for a forward paper portfolio."""
    decisions = [rec for rec in decisions if portfolio_recorded(rec, portfolio)]
    if not decisions:
        return {}
    try:
        contexts = load_symbol_margin_contexts(decisions, data_dir, portfolio, snapshot_path)
    except Exception as exc:
        return {"error": str(exc)[:200]}
    if not contexts:
        return {}
    efficient = simulate_cross_margin_account(contexts, collateral_policy="capital_efficient")
    retained = simulate_cross_margin_account(contexts, collateral_policy="full_retention")
    return {
        "portfolio": portfolio,
        "capital_efficient": efficient,
        "full_retention": retained,
        "caveat": "shared cross-margin short-perp replay using forward-recorded oracle/mark snapshots when causally available (with candle-close fallback) and exact archived funding; capital-efficient and full-retention collateral policies are bounds, not exact venue behavior; excludes margin tiers, partial liquidation execution, oracle/mark divergence, discovery-bound pauses, backstop transfer terms, ADL, corporate-action rebasing, transfer latency, account abstraction across DEXs, and discretionary top-up",
    }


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


def forward_margin_risk(decisions: list[dict], data_dir: Path, portfolio: str = "net_margin_hardened_shadow", snapshot_path: Path | None = None) -> dict:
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
        coin = BINANCE_HL_UNIVERSE[base]
        snapshots = load_hl_mark_snapshots(snapshot_path, coin) if snapshot_path is not None else None
        panel = boundary_margin_panel(pair, funding, snapshots)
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
                liquidation_exempt_time=None if ep.get("open_ended", True) else ep.get("end_time"),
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
        "caveat": "isolated short-perp margin replay using forward-recorded mark/oracle snapshots when causally available (with candle-close fallback) and exact archived funding; excludes margin tiers, liquidation penalties/recovery, oracle/mark divergence, discovery-bound reference state and liquidation pauses, backstop liquidation transfer terms, ADL, corporate-action rebasing, transfer latency, and automatic top-up",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default="artifacts/binance_hl_carry_paper/binance_hl_carry_decisions.jsonl")
    ap.add_argument("--cache", default="artifacts/binance_hl_carry_paper/cache")
    ap.add_argument("--portfolio", default="net_margin_hardened_shadow")
    ap.add_argument("--out", default="artifacts/research_loop/forward_margin_risk.json")
    ap.add_argument("--mark-snapshots", default="artifacts/crossvenue_perp_metrics_5m.jsonl")
    args = ap.parse_args()
    snapshot_path = Path(args.mark_snapshots) if args.mark_snapshots else None
    loaded = load_decisions(Path(args.decisions))
    result = forward_margin_risk(loaded, Path(args.cache), args.portfolio, snapshot_path)
    cross = forward_cross_margin_risk(loaded, Path(args.cache), args.portfolio, snapshot_path)
    if cross:
        result["cross_margin"] = cross
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe(result), indent=2))
    print(json.dumps({"wrote": str(out), "episodes": result.get("episode_count", 0), "liquidated": result.get("liquidated_count", 0)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
