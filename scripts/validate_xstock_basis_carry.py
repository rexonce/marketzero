"""Causal xstock-spot/equity-perp funding-basis validation harness.

The unit of return is initial pair notional. Position +1 means long xstock spot
and short the matching USDT perpetual; funding signs use the OKX convention that
positive funding is paid by longs and received by shorts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_funding_frame(df: pd.DataFrame) -> pd.DataFrame:
    col = "funding_rate" if "funding_rate" in df else "last_funding_rate"
    out = df[["calc_time", col]].rename(columns={col: "funding_rate"}).copy()
    out["calc_time"] = pd.to_datetime(out["calc_time"])
    out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="coerce")
    return out.dropna().drop_duplicates("calc_time").sort_values("calc_time")


def align_funding_events_to_candle_grid(
    funding: pd.Series, index: pd.DatetimeIndex
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Assign settlements to candle boundaries and preserve event counts."""
    aligned = pd.Series(0.0, index=index)
    events = pd.Series(False, index=index)
    counts = pd.Series(0, index=index, dtype=int)
    for ts, rate in funding.items():
        loc = index.searchsorted(pd.Timestamp(ts), side="left")
        if loc < len(index):
            aligned.iloc[loc] += float(rate)
            events.iloc[loc] = True
            counts.iloc[loc] += 1
    return aligned, events, counts


def align_funding_to_candle_grid(funding: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Assign each settlement to the first candle-open boundary at/after it.

    Exact grid settlements keep their boundary. Intrabar settlements are only
    knowable after the containing candle closes, so they are aggregated at the
    next boundary instead of being dropped.
    """
    return align_funding_events_to_candle_grid(funding, index)[0]


def load_pair(root: Path, base: str) -> pd.DataFrame:
    perp_path = root / "okx_equity_commodity_candles_forward" / f"{base.lower()}usdt_4h.csv"
    spot_path = root / "okx_xstock_candles_forward" / f"x{base.lower()}usdt.csv"
    funding_path = root / "okx_equity_commodity_funding_archive" / f"{base.lower()}usdt_funding.csv"
    perp = pd.read_csv(perp_path, parse_dates=["date"]).set_index("date")
    spot = pd.read_csv(spot_path, parse_dates=["date"]).set_index("date")
    funding = normalize_funding_frame(pd.read_csv(funding_path)).set_index("calc_time")
    pair = perp[["close", "volume_quote"]].join(
        spot[["close", "volume_quote"]], rsuffix="_spot", how="inner"
    ).dropna()
    pair["basis"] = np.log(pair["close"] / pair["close_spot"])
    pair["funding"], pair["funding_event"], pair["funding_event_count"] = (
        align_funding_events_to_candle_grid(funding["funding_rate"], pair.index)
    )
    return pair


def causal_trailing_event_mean(
    funding: pd.Series,
    events: int,
    event_mask: pd.Series | None = None,
    event_counts: pd.Series | None = None,
) -> pd.Series:
    """Mean of the last `events` settlements, not merely the last `events` bars.

    Multiple settlements merged into one candle boundary are replayed as
    separate observations at their mean rate; the summed cash-flow column alone
    would otherwise count them as one larger settlement.
    """
    if event_mask is None:
        event_mask = funding != 0.0
    mask = pd.Series(event_mask, index=funding.index).astype(bool)
    counts = pd.Series(1, index=funding.index) if event_counts is None else pd.Series(event_counts, index=funding.index)
    flat_values: list[float] = []
    flat_locations: list[pd.Timestamp] = []
    for ts, value, active, count in zip(funding.index, funding, mask, counts):
        if not active:
            continue
        reps = max(1, int(count))
        flat_values.extend([float(value) / reps] * reps)
        flat_locations.extend([ts] * reps)
    if not flat_values:
        return pd.Series(0.0, index=funding.index)
    event_values = pd.Series(flat_values, dtype=float)
    rolling = event_values.rolling(
        int(events), min_periods=min(int(events), max(3, int(events) // 3))
    ).mean()
    at_boundaries = pd.Series(np.nan, index=funding.index, dtype=float)
    for i, ts in enumerate(flat_locations):
        if np.isfinite(rolling.iloc[i]):
            at_boundaries.loc[ts] = float(rolling.iloc[i])
    return at_boundaries.ffill().fillna(0.0)


def desired_positions(pair: pd.DataFrame, mode: str, *, funding_events: int = 18) -> pd.Series:
    """Desired position at each candle-open boundary, using only information then public."""
    trailing = causal_trailing_event_mean(
        pair["funding"], funding_events, pair.get("funding_event"), pair.get("funding_event_count")
    )
    basis_at_prior_close = pair["basis"].shift(1).fillna(0.0)
    if mode == "carry":
        raw = (trailing > 0.0).astype(float)
    elif mode == "basis_carry":
        raw = ((trailing > 0.0) & (basis_at_prior_close > 0.0)).astype(float)
    elif mode == "two_sided_research_only":
        raw = np.sign(trailing)
    elif mode == "always_short_perp":
        raw = pd.Series(1.0, index=pair.index)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return pd.Series(raw, index=pair.index).fillna(0.0)


def replay_fixed_quantity_basis_carry(
    pair: pd.DataFrame,
    desired: pd.Series,
    *,
    cost_bps_per_leg: float | None = 5.0,
    spot_cost_bps: float | None = None,
    perp_cost_bps: float | None = None,
    return_series: bool = False,
    bar_seconds: float = 4.0 * 3600.0,
    bars_per_year: float = 2190.0,
    dividend_amounts: np.ndarray | None = None,
    dividend_net_fraction: float = 0.70,
    perp_dividend_passthrough: bool = False,
    halt_intervals: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
    financing_annual_rate: float = 0.0,
) -> dict:
    """Replay fixed-entry-quantity, dollar-initially-neutral xstock/perp pair episodes.

    Candle timestamps are OKX bar-open times. At boundary `t_i`, candle `i-1` is
    complete and funding exactly at `t_i` is paid before any rebalance. Returns are
    per unit of initial pair notional and are deliberately not compounded.
    """
    pnl = np.zeros(len(pair), dtype=np.float64)
    price_pnl = np.zeros_like(pnl)
    funding_pnl = np.zeros_like(pnl)
    cost_pnl = np.zeros_like(pnl)
    dividend_pnl = np.zeros_like(pnl)
    financing_pnl = np.zeros_like(pnl)
    active = np.zeros_like(pnl)
    contiguous = np.ones(len(pair), dtype=bool)
    if len(pair) > 1:
        diffs = pair.index.to_series().diff().dt.total_seconds().to_numpy()[1:]
        contiguous[1:] = diffs == float(bar_seconds)
    want = desired.to_numpy(dtype=np.float64).copy()
    if halt_intervals:
        # Explicit, publicly announced corporate-action halt windows are causal
        # inputs. Flatten at the window start and stay flat until the first
        # boundary at/after reopening; unlike price-ratio inference, this uses no
        # future prices and therefore cannot mistake a rebase for a return.
        for start, end in halt_intervals:
            mask = (pair.index >= pd.Timestamp(start)) & (pair.index < pd.Timestamp(end))
            want[mask.to_numpy(dtype=bool) if hasattr(mask, "to_numpy") else mask] = 0.0
    # The first row after a candle gap cannot be used as an entry boundary:
    # its "previous close" in the inner-joined row sequence is stale pre-gap
    # information. Force flat there and allow re-entry only on the next
    # contiguous boundary. Gap-interval PnL/funding is excluded rather than
    # backfilled into the new episode.
    want[~contiguous] = 0.0
    pos = 0.0
    entry_spot = entry_perp = np.nan
    spot_qty = perp_qty = 0.0
    if cost_bps_per_leg is not None:
        spot_cost_bps = float(cost_bps_per_leg) if spot_cost_bps is None else spot_cost_bps
        perp_cost_bps = float(cost_bps_per_leg) if perp_cost_bps is None else perp_cost_bps
    spot_cost_bps = 5.0 if spot_cost_bps is None else float(spot_cost_bps)
    perp_cost_bps = 5.0 if perp_cost_bps is None else float(perp_cost_bps)
    pair_cost_rate = (spot_cost_bps + perp_cost_bps) / 10_000.0
    closes = pair["close"].to_numpy(dtype=np.float64)
    spots = pair["close_spot"].to_numpy(dtype=np.float64)
    funding = pair["funding"].to_numpy(dtype=np.float64)
    for i in range(1, len(pair)):
        boundary_spot = spots[i - 1]
        boundary_perp = closes[i - 1]
        if contiguous[i] and pos != 0.0 and funding[i] != 0.0:
            # +1 is short perp, so positive funding is received. Notional moves with
            # the event-time mark price, while quantity remains fixed from entry.
            payment = pos * float(funding[i]) * (boundary_perp / entry_perp)
            funding_pnl[i] += payment
        if contiguous[i] and pos != 0.0 and dividend_amounts is not None and dividend_amounts[i] != 0.0:
            # Tokenized spot dividends are reinvested net of withholding. Derivative
            # venues that do not pass through a fixed dividend payment leave this as
            # asymmetric cash/unit benefit for a long-spot carry episode.
            dividend_pnl[i] += pos * float(dividend_net_fraction) * float(dividend_amounts[i]) / entry_spot
            if perp_dividend_passthrough:
                # Same-underlying equity perpetuals generally charge shorts the
                # gross dividend adjustment; cross-venue perpetuals documented
                # not to pass through cash dividends leave this term absent.
                dividend_pnl[i] -= pos * float(dividend_amounts[i]) / entry_perp
        target = float(want[i])
        if target != pos:
            if pos != 0.0:
                cost_pnl[i] -= pair_cost_rate * abs(pos)
            if target != 0.0:
                cost_pnl[i] -= pair_cost_rate * abs(target)
                entry_spot = boundary_spot
                entry_perp = boundary_perp
                spot_qty = target / entry_spot
                perp_qty = target / entry_perp
            pos = target
        active[i] = abs(pos)
        if pos != 0.0 and financing_annual_rate:
            financing_pnl[i] -= abs(pos) * float(financing_annual_rate) * float(bar_seconds) / (365.0 * 24.0 * 3600.0)
        if pos != 0.0 and contiguous[i]:
            # Fixed-quantity episode PnL measured from entry; delta can drift after
            # entry, which is intentional rather than assuming free continuous rebalancing.
            spot_move = (spots[i] / entry_spot) - 1.0
            perp_move = (closes[i] / entry_perp) - 1.0
            # Mark-to-market increment, not cumulative level.
            prev_spot_move = (spots[i - 1] / entry_spot) - 1.0
            prev_perp_move = (closes[i - 1] / entry_perp) - 1.0
            price_pnl[i] += pos * ((spot_move - prev_spot_move) - (perp_move - prev_perp_move))
    pnl[:] = price_pnl + funding_pnl + cost_pnl + dividend_pnl + financing_pnl
    total = float(np.sum(pnl))
    mean = float(np.mean(pnl[1:])) if len(pnl) > 1 else 0.0
    std = float(np.std(pnl[1:])) if len(pnl) > 1 else 0.0
    sharpe = mean / std * np.sqrt(float(bars_per_year)) if std > 1e-12 else 0.0
    equity = np.cumsum(pnl)
    maxdd = float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) else 0.0
    result = {
        "total_return_on_pair_notional": total,
        "price_pnl": float(np.sum(price_pnl)),
        "funding_pnl": float(np.sum(funding_pnl)),
        "cost_pnl": float(np.sum(cost_pnl)),
        "dividend_pnl": float(np.sum(dividend_pnl)),
        "financing_pnl": float(np.sum(financing_pnl)),
        "financing_annual_rate": float(financing_annual_rate),
        "sharpe": float(sharpe),
        "max_drawdown_on_pair_notional": maxdd,
        "active_fraction": float(np.mean(active[1:])),
        "n_bars": int(len(pair)),
    }
    if return_series:
        result["step_pnl"] = pd.Series(pnl, index=pair.index)
    return result


def discover_pairs(root: Path) -> list[str]:
    out = []
    for spot_path in sorted((root / "okx_xstock_candles_forward").glob("x*usdt.csv")):
        base = spot_path.name[1:-len("usdt.csv")].upper()
        if (root / "okx_equity_commodity_candles_forward" / f"{base.lower()}usdt_4h.csv").exists() and (
            root / "okx_equity_commodity_funding_archive" / f"{base.lower()}usdt_funding.csv"
        ).exists():
            out.append(base)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/xstock_basis_carry_validation.json")
    ap.add_argument("--min-mean-spot-quote-volume", type=float, default=100_000.0)
    ap.add_argument("--cost-bps-per-leg", type=float, default=None)
    ap.add_argument("--spot-cost-bps", type=float, default=35.0)
    ap.add_argument("--perp-cost-bps", type=float, default=5.0)
    args = ap.parse_args()
    root = Path(args.artifact_root)
    rows = {}
    for base in discover_pairs(root):
        try:
            pair = load_pair(root, base)
        except Exception:
            continue
        if len(pair) < 100 or float(pair["volume_quote_spot"].mean()) < args.min_mean_spot_quote_volume:
            continue
        modes = {}
        uniform_cost = args.cost_bps_per_leg is not None
        for mode in ["carry", "basis_carry", "two_sided_research_only", "always_short_perp"]:
            modes[mode] = replay_fixed_quantity_basis_carry(
                pair, desired_positions(pair, mode),
                cost_bps_per_leg=args.cost_bps_per_leg,
                spot_cost_bps=None if uniform_cost else args.spot_cost_bps,
                perp_cost_bps=None if uniform_cost else args.perp_cost_bps,
            )
        rows[base] = {
            "start": str(pair.index[0]),
            "end": str(pair.index[-1]),
            "mean_spot_quote_volume": float(pair["volume_quote_spot"].mean()),
            "mean_perp_quote_volume": float(pair["volume_quote"].mean()),
            "modes": modes,
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    uniform_cost = args.cost_bps_per_leg is not None
    out.write_text(json.dumps({
        "cost_bps_per_leg": args.cost_bps_per_leg,
        "spot_cost_bps": args.cost_bps_per_leg if uniform_cost else args.spot_cost_bps,
        "perp_cost_bps": args.cost_bps_per_leg if uniform_cost else args.perp_cost_bps,
        "pairs": rows,
    }, indent=2))
    print(json.dumps({"pairs": len(rows), "out": str(out)}))


if __name__ == "__main__":
    main()
