"""Validate fixed-quantity Binance bStock spot / Binance equity-perp carry.

Position +1 is long one unit of initial spot notional and short the same number
of underlying units in the perpetual. Unlike a continuously rebalanced return
difference, quantities are fixed at entry except for explicit dividend-reinvestment
scenario adjustments; this avoids confusing hourly basis rebalancing PnL with a
static carry trade while still exposing corporate-action hedge-ratio drift. Costs
are charged once as a conservative full round trip at entry. Observed stock-split
unit rebasing is adjusted mechanically; exact dividend reinvestment timing/price,
trading pauses, exact margin treatment, and other corporate-action costs remain
unresolved, so positive results remain research leads.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

LEVERAGED_ETF_SYMBOLS = {"SOXL", "SOXS"}
# Coarse public-underlying classification used for research risk exclusion. These
# tickers are leveraged or inverse ETF products rather than ordinary operating
# companies or broad index ETFs.
LEVERAGED_OR_INVERSE_SYMBOLS = {"SOXL", "SOXS", "TQQQ", "SQQQ", "SNXX", "KORU", "MVLL"}

SYMBOLS = [
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA", "QQQ",
]


_SPLIT_RE = re.compile(
    r"\(([A-Z0-9]+)\)\s+(\d+(?:\.\d+)?)-for-(\d+(?:\.\d+)?)\s+(?:forward|reverse)\s+stock split",
    re.IGNORECASE,
)


def load_split_events(path: Path) -> dict[str, list[dict]]:
    """Parse observed Binance split notices into coarse price-adjustment events.

    Binance's perpetual oracle generally rebased after the 01:00 UTC eligibility
    snapshot in the observed SNDK case, so the effective boundary is snapshot+1h.
    This is adequate for mechanical unit-rebase accounting but does not model the
    spot trading suspension or any real pause/liquidity cost around the event.
    """
    events: dict[str, list[dict]] = {}
    seen_versions = set()
    if not path.exists():
        return events
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        title = row.get("title") or ""
        match = _SPLIT_RE.search(title)
        if not match:
            continue
        symbol = match.group(1).upper()
        ratio = float(match.group(2)) / float(match.group(3))
        text = row.get("text") or ""
        snap = re.search(
            rf"snapshot\s+at\s+(\d{{4}}-\d{{2}}-\d{{2}} \d{{2}}:\d{{2}})",
            text,
            flags=re.IGNORECASE,
        )
        if not snap:
            continue
        snapshot = pd.Timestamp(snap.group(1), tz="UTC").tz_localize(None)
        # Revised CMS notices are immutable new versions, but identical split
        # terms must still represent one economic unit rebase.
        version_key = (symbol, snapshot.isoformat(), round(ratio, 12))
        if version_key in seen_versions:
            continue
        seen_versions.add(version_key)
        events.setdefault(symbol, []).append({
            "type": "split",
            "symbol": symbol,
            "ratio_new_per_old": ratio,
            "snapshot_ts": snapshot.isoformat(),
            "adjustment_boundary": (snapshot + pd.Timedelta(hours=1)).isoformat(),
            "source_article": row.get("code"),
            "caveat": "mechanical unit rebase only; pauses, rounding, margin liquidation, and trading resumption risk are excluded",
        })
    return events


def adjust_for_splits(panel: pd.DataFrame, symbol: str, events: dict[str, list[dict]]) -> pd.DataFrame:
    out = panel.copy()
    for event in events.get(symbol, []):
        ratio = float(event["ratio_new_per_old"])
        boundary = pd.Timestamp(event["adjustment_boundary"])
        pre = out.index < boundary
        # A split is a unit rebase, not economic PnL. Dividing pre-event prices
        # by new-units-per-old-unit makes the series approximately continuous;
        # reverse splits are handled by the same formula because ratio < 1.
        price_cols = [col for col in ["spot", "perp", "spot_open", "perp_open"] if col in out]
        out.loc[pre, price_cols] = out.loc[pre, price_cols] / ratio
    return out


def merge_recorded_and_reconstructed_funding(recorded: pd.DataFrame, reconstructed: pd.DataFrame) -> pd.DataFrame:
    """Use recorded settlements where available and estimates only outside them."""
    if reconstructed is None or not len(reconstructed):
        return recorded
    if not len(recorded):
        return reconstructed
    cols = ["calc_time", "last_funding_rate"]
    rec = recorded.copy()
    est = reconstructed.copy()
    rec_minutes = set((pd.to_numeric(rec["calc_time"], errors="coerce") // 60_000).dropna().astype(int))
    keep = ~((pd.to_numeric(est["calc_time"], errors="coerce") // 60_000).astype("Int64").isin(rec_minutes))
    return pd.concat([rec[cols], est.loc[keep.fillna(False), cols]], ignore_index=True)


def load_pair(
    root: Path,
    base: str,
    split_events: dict[str, list[dict]] | None = None,
    dividend_events: dict[str, list[dict]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    spot = pd.read_csv(
        root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv",
        parse_dates=["date"],
    ).set_index("date")
    recorded_path = root / "binance_equity_futures" / f"{base.lower()}usdt_funding.csv"
    reconstructed_path = root / "binance_equity_funding_reconstructed" / f"{base.lower()}usdt_funding_reconstructed.csv"
    recorded = pd.read_csv(recorded_path) if recorded_path.exists() else pd.DataFrame(columns=["calc_time", "last_funding_rate"])
    estimated = pd.read_csv(reconstructed_path) if reconstructed_path.exists() else pd.DataFrame(columns=["calc_time", "last_funding_rate"])
    funding = merge_recorded_and_reconstructed_funding(recorded, estimated)
    if not len(funding):
        raise RuntimeError(f"no recorded or reconstructed funding history for {base}")
    # Settlement timestamps can carry sub-minute/ms jitter in the archive. The
    # economically meaningful boundary is the settlement minute; preserving
    # jitter would shift payment alignment to the following hourly candle.
    funding["time_exact"] = pd.to_datetime(pd.to_numeric(funding["calc_time"]), unit="ms")
    funding["time"] = funding["time_exact"].dt.floor("min")
    funding["funding_rate"] = pd.to_numeric(funding["last_funding_rate"], errors="coerce")
    perp = pd.read_csv(root / "binance_equity_futures" / f"{base.lower()}usdt_1h.csv")
    daily_path = root / "binance_equity_futures_daily" / f"{base.lower()}usdt_1h.csv"
    if daily_path.exists():
        perp = pd.concat([perp, pd.read_csv(daily_path)], ignore_index=True)
        perp = perp.drop_duplicates("open_time", keep="last").sort_values("open_time")
    perp["date"] = pd.to_datetime(pd.to_numeric(perp["open_time"]), unit="ms")
    perp = perp.set_index("date")

    idx = spot.index.intersection(perp.index)
    out = pd.DataFrame(index=idx)
    out["spot"] = pd.to_numeric(spot["close"].reindex(idx), errors="coerce")
    out["perp"] = pd.to_numeric(perp["close"].reindex(idx), errors="coerce")
    spot_open = spot["open"] if "open" in spot else spot["close"]
    perp_open = perp["open"] if "open" in perp else perp["close"]
    out["spot_open"] = pd.to_numeric(spot_open.reindex(idx), errors="coerce")
    out["perp_open"] = pd.to_numeric(perp_open.reindex(idx), errors="coerce")
    out = out.dropna()
    out = adjust_for_splits(out, base, split_events or {})
    out["fund"] = 0.0
    out["fund_event"] = np.nan
    out["special_fund_event"] = np.nan
    special_times = []
    for event in (dividend_events or {}).get(base, []):
        try:
            special_time = pd.Timestamp(event["special_funding_time"])
            if special_time.tzinfo is not None:
                special_time = special_time.tz_convert("UTC").tz_localize(None)
            special_times.append(special_time.floor("min"))
        except (KeyError, TypeError, ValueError):
            continue
    funding = funding.dropna(subset=["funding_rate"]).sort_values("time")
    for ts, exact_ts, rate in zip(funding["time"], funding["time_exact"], funding["funding_rate"]):
        # The payment is only knowable at its settlement timestamp. Assign it to
        # the first available candle boundary at/after that timestamp. Dividend
        # atoms are excluded from ordinary funding because their gross short-perp
        # payment and net long-bStock receipt are modeled explicitly downstream;
        # otherwise recorded atoms would be charged twice.
        loc = out.index.searchsorted(ts, side="left")
        if loc < len(out):
            # Dividend adjustments are separate rows emitted about one second
            # after the ordinary settlement boundary. Ordinary funding rows can
            # carry millisecond jitter, but they belong to the boundary itself;
            # requiring a post-boundary delay prevents a negative ordinary rate
            # at the same minute from being dropped as a dividend atom.
            is_special = float(rate) < 0.0 and any(
                0.5 <= (exact_ts - special_time).total_seconds() <= 120.0
                for special_time in special_times
            )
            if is_special:
                out.iloc[loc, out.columns.get_loc("special_fund_event")] = float(rate)
            else:
                out.iloc[loc, out.columns.get_loc("fund")] += float(rate)
                out.iloc[loc, out.columns.get_loc("fund_event")] = float(rate)
    return out, funding


def trim_panel_to_funding_coverage(panel: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Drop price-only tail rows whose funding cashflows are not yet measurable."""
    if not len(funding) or "time" not in funding:
        return panel.iloc[:0]
    coverage_end = pd.Timestamp(funding["time"].max()).floor("min")
    return panel[panel.index <= coverage_end]


def load_panels(
    root: Path,
    symbols: list[str],
    include_funding: bool = False,
    dividend_events: dict[str, list[dict]] | None = None,
):
    panels = {}
    funding_map = {}
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    for base in symbols:
        try:
            panels[base], funding_map[base] = load_pair(root, base, split_events, dividend_events)
        except Exception as exc:
            print(f"skip {base}: {exc}")
    common = None
    for panel in panels.values():
        common = panel.index if common is None else common.intersection(panel.index)
    if common is not None:
        common = common.sort_values()
    if include_funding:
        return panels, common, funding_map
    return panels, common


def select_by_training_funding(
    panels: dict[str, pd.DataFrame], train_end: pd.Timestamp, top_n: int
) -> tuple[list[str], list[tuple[float, str]]]:
    means = []
    for base, panel in panels.items():
        train = panel[panel.index < train_end]
        if len(train):
            # Ranking by mean over the same hourly grid is equivalent to total
            # training funding; zero non-settlement hours only rescale all names.
            means.append((float(train["fund"].mean()), base))
    return [base for _, base in sorted(means, reverse=True)[:top_n]], sorted(means, reverse=True)


def merge_dividend_event_maps(*event_maps: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Merge dividend sources while keeping one economic event per symbol/ex-date.

    Venue-specific Binance notices are passed after generic Yahoo rows. When both
    describe the same distribution date, the later venue-specific estimate wins;
    otherwise a single held hedge would book the same cashflow twice.
    """
    by_key: dict[tuple[str, str], dict] = {}
    for event_map in event_maps:
        for symbol, rows in event_map.items():
            for row in rows:
                key = (str(symbol).upper(), str(row.get("ex_date", "")))
                by_key[key] = dict(row, symbol=str(symbol).upper())
    merged: dict[str, list[dict]] = {}
    for (symbol, _ex_date), row in sorted(by_key.items()):
        merged.setdefault(symbol, []).append(row)
    return merged


def load_dividend_events(path: Path) -> dict[str, list[dict]]:
    """Load external cash dividends and convert them to Binance US-equity special-funding times."""
    events: dict[str, list[dict]] = {}
    if not path.exists():
        return events
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ex_date = pd.Timestamp(row["ex_date"]).date()
        # Binance's documented US-equity process executes special dividend funding
        # at 20:00 ET on the calendar day before the ex-dividend date.
        settlement_et = pd.Timestamp(ex_date, tz=ZoneInfo("America/New_York")) - pd.Timedelta(days=1) + pd.Timedelta(hours=20)
        # The midnight-ET Timestamp constructor above represents 00:00 on ex-date;
        # subtracting one day then adding 20h is exactly 20:00 ET on ex_date-1.
        settlement_utc = settlement_et.tz_convert("UTC").tz_localize(None)
        item = dict(row)
        item["special_funding_time"] = settlement_utc.isoformat()
        events.setdefault(row["symbol"].upper(), []).append(item)
    return events


def fixed_quantity_step_returns(
    panel: pd.DataFrame,
    dividend_events: list[dict] | None = None,
    split_events: list[dict] | None = None,
    dividend_withholding_rate: float = 0.30,
    spot_entry_price: float | None = None,
    perp_entry_price: float | None = None,
    dividend_mode: str = "sell_rebalance",
) -> pd.DataFrame:
    """Exact linear quantity-aware price and funding cash per initial pair notional.

    ``sell_rebalance`` is the idealized legacy case: reinvested dividend units are
    sold immediately at their reinvestment value, so the original unit hedge is
    preserved. ``hold_reinvested`` keeps those extra bStock units and therefore
    leaves a residual long unit mismatch. ``short_rebalance`` increases the perp
    short by the same added units. All modes are hourly approximations because
    Binance does not publish the exact reinvestment execution timestamp/price.
    """
    if dividend_mode not in {"sell_rebalance", "hold_reinvested", "short_rebalance"}:
        raise ValueError(f"unsupported dividend_mode: {dividend_mode}")
    out = panel.copy()
    spot0 = float(out["spot"].iloc[0]) if spot_entry_price is None else float(spot_entry_price)
    perp0 = float(out["perp"].iloc[0]) if perp_entry_price is None else float(perp_entry_price)
    # Binance equity perps are unit-contracts on the same underlying share. The
    # initial hedge therefore fixes a unit quantity, not equal dollar notionals;
    # using inverse prices on both legs would silently open a basis-ratio-dependent
    # residual position whenever spot and perp entry prices differ.
    initial_spot_qty = 1.0 / spot0
    initial_perp_qty = initial_spot_qty
    spot_qtys = pd.Series(initial_spot_qty, index=out.index, dtype=float)
    perp_qtys = pd.Series(initial_perp_qty, index=out.index, dtype=float)
    out["dividend_ret"] = 0.0
    rebalance_price_ret = pd.Series(0.0, index=out.index, dtype=float)

    def event_time(event: dict) -> pd.Timestamp:
        try:
            value = pd.Timestamp(event.get("special_funding_time"))
        except (TypeError, ValueError):
            return pd.Timestamp.max
        if pd.isna(value):
            return pd.Timestamp.max
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return value

    # For ordinary equities Binance shorts pay the gross dividend adjustment while
    # the long bStock receives only the net reinvested amount. The net receipt is
    # booked once as the value of the newly reinvested units; subsequent PnL on
    # those units is represented through the time-varying quantity series. In
    # sell_rebalance mode those units are implicitly liquidated immediately.
    for event in sorted(dividend_events or [], key=event_time):
        settlement = event_time(event)
        if settlement == pd.Timestamp.max:
            continue
        loc = out.index.searchsorted(settlement, side="left")
        if loc <= 0 or loc >= len(out):
            continue
        future_ratio = 1.0
        for split in split_events or []:
            if pd.Timestamp(split["adjustment_boundary"]) > settlement:
                future_ratio *= float(split["ratio_new_per_old"])
        if str(event.get("symbol", "")).upper() in LEVERAGED_ETF_SYMBOLS:
            # Binance excludes leveraged ETFs from special dividend funding. Their
            # bStock distribution benefit is therefore not a symmetric withholding
            # leakage; omit it conservatively rather than booking an incorrect loss.
            continue
        cash_per_adjusted_unit = float(event["cash_amount_usd"]) / future_ratio
        current_spot_qty = float(spot_qtys.iloc[loc])
        current_perp_qty = float(perp_qtys.iloc[loc])
        gross_short_payment = cash_per_adjusted_unit * current_perp_qty
        net_spot_receipt = (1.0 - float(dividend_withholding_rate)) * cash_per_adjusted_unit * current_spot_qty
        out.iloc[loc, out.columns.get_loc("dividend_ret")] += net_spot_receipt - gross_short_payment

        if dividend_mode == "sell_rebalance":
            continue
        open_price = float(out["spot_open"].iloc[loc]) if "spot_open" in out and np.isfinite(out["spot_open"].iloc[loc]) else np.nan
        reinvest_price = open_price if open_price > 0.0 else float(out["spot"].iloc[loc])
        if reinvest_price <= 0.0 or not np.isfinite(reinvest_price):
            continue
        added_units = net_spot_receipt / reinvest_price
        if not np.isfinite(added_units) or added_units <= 0.0:
            continue
        spot_close = float(out["spot"].iloc[loc])
        if np.isfinite(spot_close):
            # Reinvestment at the candle open creates exposure inside that same
            # candle. The lagged quantity series below only begins at the next
            # close-to-close step, so book this open-to-close component once here.
            rebalance_price_ret.iloc[loc] += added_units * (spot_close - reinvest_price)
        if dividend_mode == "short_rebalance":
            perp_close = float(out["perp"].iloc[loc])
            perp_open = float(out["perp_open"].iloc[loc]) if "perp_open" in out and np.isfinite(out["perp_open"].iloc[loc]) else perp_close
            if np.isfinite(perp_open) and np.isfinite(perp_close):
                rebalance_price_ret.iloc[loc] -= added_units * (perp_close - perp_open)
            perp_qtys.iloc[loc:] += added_units
        spot_qtys.iloc[loc:] += added_units

    out["spot_qty"] = spot_qtys
    out["perp_qty"] = perp_qtys
    out["hedge_unit_mismatch"] = spot_qtys - perp_qtys

    # Position quantities are lagged into each close-to-close step: a reinvested
    # or rebalanced quantity at row t affects the move after that boundary, not
    # the move that led into it. With no dividend events this exactly reduces to
    # the original fixed-unit accounting.
    spot_qty_start = spot_qtys.shift(1)
    perp_qty_start = perp_qtys.shift(1)
    out["price_ret"] = (
        spot_qty_start * out["spot"].diff() - perp_qty_start * out["perp"].diff()
    ).fillna(0.0) + rebalance_price_ret
    # When an explicit prior-boundary entry price is supplied, the first row's
    # close-to-close diff is undefined but economically real: include the move
    # from that executable boundary price to the first available candle close.
    out.iloc[0, out.columns.get_loc("price_ret")] = (
        initial_spot_qty * (float(out["spot"].iloc[0]) - spot0)
        - initial_perp_qty * (float(out["perp"].iloc[0]) - perp0)
    )
    # Positive funding is received by the short-perp leg. Funding rows are
    # aligned to candle-open boundaries, so the prior candle close is the price
    # at that boundary; using the same row's close would value cash one hour late.
    # Quantity is likewise the quantity already held before that boundary.
    # The first boundary in a sliced holdout is before the hedge can exist.
    boundary_perp = out["perp"].shift(1)
    boundary_perp_qty = perp_qtys.shift(1)
    out["funding_ret"] = out["fund"] * boundary_perp_qty * boundary_perp
    out.loc[out.index[0], "funding_ret"] = 0.0
    out["funding_ret"] = out["funding_ret"].fillna(0.0)
    return out


def evaluate_static_carry(
    panels: dict[str, pd.DataFrame],
    common: pd.DatetimeIndex,
    selected: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    roundtrip_cost_bps: float,
    verbose: bool = False,
    charge_cost: bool = True,
    quantity_start: pd.Timestamp | None = None,
    dividend_events: dict[str, list[dict]] | None = None,
    split_events: dict[str, list[dict]] | None = None,
    dividend_mode: str = "sell_rebalance",
) -> dict:
    rows = []
    pair_details = {}
    for base in selected:
        full_panel = panels[base].reindex(common).dropna(subset=["spot", "perp"])
        entry_start = quantity_start if quantity_start is not None else start
        entry_panel = full_panel[full_panel.index >= entry_start]
        if len(entry_panel) < 3:
            continue
        z_full = fixed_quantity_step_returns(
            entry_panel,
            dividend_events=(dividend_events or {}).get(base, []),
            split_events=(split_events or {}).get(base, []),
            dividend_mode=dividend_mode,
        )
        if end is None:
            z = z_full[z_full.index >= start].copy()
        else:
            z = z_full[(z_full.index >= start) & (z_full.index < end)].copy()
        if len(z) < 2:
            continue
        step = z["price_ret"] + z["funding_ret"] + z["dividend_ret"]
        step = step.copy()
        if charge_cost:
            step.iloc[0] -= float(roundtrip_cost_bps) / 10_000.0
        equity = step.cumsum()
        peaks = np.maximum.accumulate(np.r_[0.0, equity.to_numpy(dtype=float)])[1:]
        detail = {
            "total": float(step.sum()),
            "price": float(z["price_ret"].sum()),
            "funding": float(z["funding_ret"].sum()),
            "dividend_leakage": float(z["dividend_ret"].sum()),
            "final_hedge_unit_mismatch": float(z["hedge_unit_mismatch"].iloc[-1]) if "hedge_unit_mismatch" in z else 0.0,
            "max_abs_hedge_unit_mismatch": float(z["hedge_unit_mismatch"].abs().max()) if "hedge_unit_mismatch" in z else 0.0,
            "max_drawdown": float((peaks - equity.to_numpy(dtype=float)).max()),
        }
        pair_details[base] = detail
        rows.append(step)
        if verbose:
            print(base, {k: round(v * 100.0, 3) for k, v in detail.items()})
    if not rows:
        return {}
    portfolio = pd.concat(rows, axis=1).mean(axis=1)
    std = float(portfolio.std())
    if len(portfolio.index) > 1:
        bar_seconds = float(pd.Series(portfolio.index).diff().dropna().dt.total_seconds().median())
    else:
        bar_seconds = 3600.0
    entry_baseline_row = quantity_start is None or pd.Timestamp(quantity_start) == pd.Timestamp(start)
    elapsed_seconds = (portfolio.index[-1] - portfolio.index[0]).total_seconds()
    if not entry_baseline_row:
        # A continuing hedge already exists at the first candle boundary, so the
        # first candle itself is part of the holding period. A fresh hedge is only
        # established at the first candle close, which is already the first diff row.
        elapsed_seconds += bar_seconds
    days = max(elapsed_seconds / 86400.0, 1e-9)
    return {
        "total_return": float(portfolio.sum()),
        "annualized_simple_return": float(portfolio.sum() * 365.0 / days),
        "sharpe": float(portfolio.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "mean_price_pnl": float(np.mean([x["price"] for x in pair_details.values()])),
        "mean_funding_pnl": float(np.mean([x["funding"] for x in pair_details.values()])),
        "mean_dividend_leakage": float(np.mean([x["dividend_leakage"] for x in pair_details.values()])),
        "mean_final_hedge_unit_mismatch": float(np.mean([x["final_hedge_unit_mismatch"] for x in pair_details.values()])),
        "max_abs_hedge_unit_mismatch": float(max(x["max_abs_hedge_unit_mismatch"] for x in pair_details.values())),
        "max_pair_drawdown": float(max(x["max_drawdown"] for x in pair_details.values())),
        "n_pairs": len(rows),
        "days": float(days),
        "pairs": pair_details,
    }


def run_validation(root: Path) -> dict:
    dividend_events = merge_dividend_event_maps(
        load_dividend_events(root / "binance_equity_dividend_events.jsonl"),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    panels, common = load_panels(root, SYMBOLS, dividend_events=dividend_events)
    if common is None or not len(common):
        raise RuntimeError("no overlapping Binance spot/perp panels")
    train_end = pd.Timestamp("2026-10-15")
    start = pd.Timestamp("2026-10-16")
    selected, ranking = select_by_training_funding(panels, train_end, 8)
    carry_kwargs = {"dividend_events": dividend_events, "split_events": split_events}
    scenarios = {}
    # Cost ladder from exact public execution measurement: conservative taker,
    # maker adverse-selection under zero-fee promotion, stressed maker fills, and
    # a maker entry followed by a forced taker exit. These are scenarios, not a
    # queue-priority or fill-probability simulator.
    cost_ladder = [
        ("taker_roundtrip28", 28.0),
        ("maker_measured_roundtrip2p5", 2.5),
        ("maker_stress_roundtrip5", 5.0),
        ("maker_entry_forced_taker_exit17", 17.0),
    ]
    for label, cost in cost_ladder:
        scenarios[f"{label}_all16"] = evaluate_static_carry(
            panels, common, list(panels), start, None, cost, **carry_kwargs
        )
        scenarios[f"{label}_top8train14"] = evaluate_static_carry(
            panels, common, selected, start, None, cost, **carry_kwargs
        )
        scenarios[f"{label}_top8train14_noSNDK"] = evaluate_static_carry(
            panels, common, [x for x in selected if x != "SNDK"], start, None, cost, **carry_kwargs
        )
    for dividend_mode in ["hold_reinvested", "short_rebalance"]:
        scenarios[f"taker_roundtrip28_top8train14_{dividend_mode}"] = evaluate_static_carry(
            panels, common, selected, start, None, 28.0, dividend_mode=dividend_mode, **carry_kwargs
        )
        scenarios[f"maker_measured_roundtrip2p5_top8train14_{dividend_mode}"] = evaluate_static_carry(
            panels, common, selected, start, None, 2.5, dividend_mode=dividend_mode, **carry_kwargs
        )
    scenarios["taker_top8_oct16_31"] = evaluate_static_carry(
        panels, common, selected, start, pd.Timestamp("2026-11-01"), 28.0, **carry_kwargs
    )
    scenarios["taker_top8_november_continuing"] = evaluate_static_carry(
        panels, common, selected, pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-01"), 28.0,
        charge_cost=False, quantity_start=start, **carry_kwargs,
    )
    scenarios["taker_top8_december_continuing_reconstructed_unverified"] = evaluate_static_carry(
        panels, common, selected, pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-14"), 28.0,
        charge_cost=False, quantity_start=start, **carry_kwargs,
    )
    for scenario in scenarios.values():
        if not scenario:
            continue
        # Returns elsewhere are per unit of one-side pair notional. Because the
        # spot leg is fully paid for, even a perfect hedge consumes at least
        # 1x capital before perp margin. These scenarios are simple capital
        # denominators, not claims about Binance portfolio-margin eligibility.
        scenario["capital_adjusted"] = {
            f"spot_plus_{int(buffer * 100)}pct_perp_margin_buffer": {
                "total_return_on_capital": scenario["total_return"] / (1.0 + buffer),
                "annualized_simple_return_on_capital": scenario["annualized_simple_return"] / (1.0 + buffer),
            }
            for buffer in [0.2, 0.5, 1.0]
        }
    return {
        "split_events": load_split_events(root / "binance_corporate_actions_forward.jsonl"),
        "funding_source": "recorded monthly settlements where available; reconstructed linearly weighted premium only outside recorded coverage",
        "caveat": "quantity-aware price/funding accounting with observed split unit rebasing and scenario-specific roundtrip cost; dividend modes approximate sell/hold/short-rebalance choices at hourly granularity, but exact reinvestment timing/price, execution cost, pauses, margin liquidations, collateral haircuts, portfolio-margin eligibility, and transfer latency are not modelled",
        "train_end": str(train_end),
        "holdout_start": str(start),
        "common_rows": int(len(common)),
        "common_start": str(common[0]),
        "common_end": str(common[-1]),
        "selected_top8": selected,
        "training_ranking": [{"symbol": b, "mean_hourly_grid_funding": float(v)} for v, b in ranking],
        "scenarios": scenarios,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_samevenue_carry_validation.json")
    args = ap.parse_args()
    result = run_validation(Path(args.artifact_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    top = result["scenarios"]["taker_roundtrip28_top8train14"]
    print(json.dumps({
        "selected": result["selected_top8"],
        "taker_top8_total_pct": round(100.0 * top["total_return"], 3),
        "taker_top8_ann_pct": round(100.0 * top["annualized_simple_return"], 2),
        "taker_top8_sharpe": round(top["sharpe"], 2),
        "mean_funding_pct": round(100.0 * top["mean_funding_pnl"], 3),
        "mean_price_pct": round(100.0 * top["mean_price_pnl"], 3),
    }, indent=2))


if __name__ == "__main__":
    main()
