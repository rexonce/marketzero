"""Forward paper tracker for Binance bStock spot / Hyperliquid equity-perp carry.

Research-only prospective experiment. Position +w means long the Binance bStock
spot token and short the matching Hyperliquid xyz equity perpetual. Immutable
decision rows record the causal frozen selection, public funding state, and
two-venue displayed-book entry costs.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.config import Config
from scripts.crossvenue_perp_recorder import _hl_book_cost, _post
from scripts.download_equity_dividend_events import fetch_dividends
from scripts.validate_binance_samevenue_carry import load_dividend_events
from scripts.validate_xstock_basis_carry import (
    align_funding_to_candle_grid,
    replay_fixed_quantity_basis_carry,
)

BINANCE_SPOT = "https://data-api.binance.vision/api/v3"
HL_INFO = "https://api.hyperliquid.xyz/info"
XYZ_SPECIFICATION_INDEX = "https://docs.trade.xyz/consolidated-resources/specification-index.md"


def _html_cell_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value)
    return " ".join(html.unescape(text).split())


def fetch_xyz_specification_index(timeout: float = 15.0) -> dict[str, dict]:
    """Fetch current official trade[XYZ] contract specifications.

    Hyperliquid's public metadata API omits margin mode for xyz markets. The
    official specification index is therefore a required causal eligibility
    input for cross-margin/backstop-aware research shadows.
    """
    response = requests.get(XYZ_SPECIFICATION_INDEX, timeout=timeout)
    response.raise_for_status()
    rows = re.findall(r'<tr data-market-coin="([^"]+)">(.*?)</tr>', response.text, flags=re.S)
    out = {}
    for coin, row in rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        if len(cells) < 11:
            continue
        values = [_html_cell_text(cell) for cell in cells[:11]]
        out[html.unescape(coin)] = {
            "instrument": values[0],
            "underlying": values[2],
            "max_leverage_spec": values[3],
            "discovery_bound": values[4],
            "discovery_bound_resets": values[5],
            "margin_mode": values[6],
            "external_session_hours": values[7],
            "internal_session_hours": values[8],
            "funding_rate_multiplier": values[9],
            "mark_clamp": values[10],
        }
    if not out:
        raise RuntimeError("no xyz specification rows parsed")
    return out


def cross_margin_verified(meta: dict) -> bool:
    """Whether an authoritative causal contract spec verifies cross margin."""
    return " ".join(str((meta or {}).get("margin_mode") or "").lower().split()) == "cross margin"

# Publicly announced historical cross-venue split halt. trade[XYZ] settled all
# xyz:SNDK positions shortly after the 2026-11-19 21:00 UTC Nasdaq close, while
# Binance spot resumed after split processing around 2026-11-20 14:30 UTC. The
# conservative replay stays flat until both sides can realistically be reopened.
CORPORATE_ACTION_HALT_INTERVALS = {
    "SNDK": [("2026-11-19 21:00:00", "2026-11-20 14:30:00")],
}

# Ex ante overlap between liquid Binance bStocks and Hyperliquid xyz single-name
# equity perpetuals. QQQ/SPY are excluded because Hyperliquid trades broad-index
# contracts rather than those exact ETF underlyings.
BINANCE_HL_UNIVERSE = {
    "AMD": "xyz:AMD", "CRCL": "xyz:CRCL", "GOOGL": "xyz:GOOGL",
    "INTC": "xyz:INTC", "LITE": "xyz:LITE", "MRVL": "xyz:MRVL",
    "MSTR": "xyz:MSTR", "MU": "xyz:MU", "NVDA": "xyz:NVDA",
    "SKHY": "xyz:SKHY", "SNDK": "xyz:SNDK", "SOXL": "xyz:SOXL",
    "SOXS": "xyz:SOXS", "SPCX": "xyz:SPCX", "TSLA": "xyz:TSLA",
}

LIQUIDITY_SHADOW_CONFIG = {
    "max_entry_two_leg_impact_bps": 25.0,
    "candidate_count": 12,
    "target_weight": 1.0 / 8.0,
    "require_cross_margin_perp": True,
}

NET_CAPACITY_SHADOW_CONFIG = {
    "max_entry_two_leg_impact_bps": 25.0,
    "candidate_count": 15,
    "target_weight": 1.0 / 8.0,
    "require_cross_margin_perp": True,
    "holding_horizon_days": 90.0,
    "safety_margin_annual": 0.01,
    "leverage_cap": 5.0,
}

# Separate forward challenger, versioned away from net_capacity_shadow: keep
# existing positions through transient input gaps, require a negative carry
# floor before exiting, and cap leverage lower after isolated-margin stress
# showed 5x liquidations in high-beta names.
NET_MARGIN_HARDENED_SHADOW_CONFIG = {
    **NET_CAPACITY_SHADOW_CONFIG,
    "leverage_cap": 3.0,
    "exit_floor_annual": -0.01,
    "max_missing_data_rows": 6,
}

FROZEN_BINANCE_HL_CONFIG = {
    "selection_funding_hours": 336,
    "min_selection_funding_hours": 300,
    "freeze_after_initial_selection": True,
    "max_active_pairs": 8,
    "paper_equity_usdt": 100000.0,
    "spot_cost_bps": 10.0,
    "perp_cost_bps": 4.5,
    "financing_annual_rate": 0.035,
    "maker_promo_cost_bps": 1.5,
    "freshness_seconds": 1800,
    "execution_lag_bars": 1,
    "validation_note": "cross-venue research-only hedge pilot; corporate actions, oracle divergence, margin, collateral, transfer latency, and counterparty risk remain unresolved",
}


def binance_symbol(base: str) -> str:
    return f"{base.upper()}BUSDT"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def update_binance_bstock_candles(base: str, cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{base.lower()}_binance_1h.csv"
    asof_ms = _now_ms()
    df = _read_csv(path)
    if len(df):
        for col in ["open_time", "close_time"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # Never persist or build upon an in-progress candle. A partially written
        # row would otherwise freeze its incomplete close into the forward tape.
        df = df[df["close_time"] < asof_ms].copy()
        start_ms = int(df["open_time"].max()) + 3_600_000 if len(df) else int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)
    else:
        start_ms = int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)
    rows = []
    cursor = start_ms
    end_ms = asof_ms
    while cursor < end_ms:
        response = requests.get(
            f"{BINANCE_SPOT}/klines",
            params={
                "symbol": binance_symbol(base), "interval": "1h",
                "startTime": cursor, "endTime": end_ms, "limit": 1000,
            },
            timeout=15,
        )
        response.raise_for_status()
        batch = response.json()
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if len(batch) < 1000 or last_open <= cursor:
            break
        cursor = last_open + 3_600_000
        time.sleep(0.05)
    if rows:
        add = pd.DataFrame(rows, columns=[
            "open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
        ])
        df = pd.concat([df, add], ignore_index=True) if len(df) else add
    if not len(df):
        raise RuntimeError(f"no Binance candles for {base}")
    for col in ["open_time", "close_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["close_time"] < asof_ms].copy()
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df.to_csv(path, index=False)
    complete = df.copy()
    complete["date"] = pd.to_datetime(complete["open_time"], unit="ms")
    return complete.set_index("date")


def update_hl_candles(coin: str, cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = coin.lower().replace(":", "_")
    path = cache_dir / f"{safe}_1h.csv"
    asof_ms = _now_ms()
    df = _read_csv(path)
    if len(df):
        df["t"] = pd.to_numeric(df["t"], errors="coerce")
        df["T"] = pd.to_numeric(df["T"], errors="coerce")
        df = df[df["T"] < asof_ms].copy()
        start_ms = int(df["t"].max()) + 3_600_000 if len(df) else int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)
    else:
        start_ms = int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)
    rows = []
    cursor = start_ms
    end_ms = asof_ms
    while cursor < end_ms:
        batch = _post({"type": "candleSnapshot", "req": {
            "coin": coin, "interval": "1h", "startTime": cursor, "endTime": end_ms,
        }})
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1]["t"])
        if len(batch) < 1000 or last_open <= cursor:
            break
        cursor = last_open + 3_600_000
        time.sleep(0.05)
    if rows:
        add = pd.DataFrame(rows)
        df = pd.concat([df, add], ignore_index=True) if len(df) else add
    if not len(df):
        raise RuntimeError(f"no Hyperliquid candles for {coin}")
    for col in ["t", "T", "o", "h", "l", "c", "v"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["T"] < asof_ms].copy()
    df = df.drop_duplicates("t").sort_values("t")
    df["date"] = pd.to_datetime(df["t"], unit="ms")
    df.to_csv(path, index=False)
    complete = df.copy()
    return complete.set_index("date")


def update_hl_funding(coin: str, cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = coin.lower().replace(":", "_")
    path = cache_dir / f"{safe}_funding.csv"
    df = _read_csv(path)
    if len(df):
        last = pd.to_datetime(df["time"]).max()
        start_ms = int(last.timestamp() * 1000) + 1
    else:
        start_ms = int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)
    end_ms = _now_ms()
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _post({"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_ms})
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        times = [int(x["time"]) for x in batch]
        last_ms = max(times)
        # The public endpoint truncates long responses at 500 rows; keep paging
        # rather than silently accepting a truncated funding history.
        if len(batch) < 500 or last_ms <= cursor:
            break
        cursor = last_ms + 1
        time.sleep(0.05)
    if rows:
        add = pd.DataFrame(rows)
        add["time"] = pd.to_datetime(pd.to_numeric(add["time"]), unit="ms")
        add["funding_rate"] = pd.to_numeric(add["fundingRate"], errors="coerce")
        df = pd.concat([df, add], ignore_index=True) if len(df) else add
    if not len(df):
        raise RuntimeError(f"no Hyperliquid funding for {coin}")
    df["time"] = pd.to_datetime(df["time"])
    df["funding_rate"] = pd.to_numeric(
        df["funding_rate"] if "funding_rate" in df else df["fundingRate"], errors="coerce"
    )
    df = df.drop_duplicates("time").sort_values("time")
    df.to_csv(path, index=False)
    return df


def load_pair_caches(base: str, coin: str, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spot = update_binance_bstock_candles(base, data_dir / "binance")
    perp = update_hl_candles(coin, data_dir / "hl_candles")
    funding = update_hl_funding(coin, data_dir / "hl_funding")
    return spot, perp, funding


def trailing_settled_funding_mean(funding: pd.DataFrame, boundary: pd.Timestamp,
                                  *, events: int, min_events: int, max_age_hours: float | None = 2.0) -> float:
    rows = funding[pd.to_datetime(funding["time"]) <= boundary].copy()
    rows["funding_rate"] = pd.to_numeric(rows["funding_rate"], errors="coerce")
    rows = rows.dropna(subset=["funding_rate"])
    if not len(rows):
        return float("nan")
    if max_age_hours is not None:
        latest_age_hours = (pd.Timestamp(boundary) - pd.to_datetime(rows["time"]).max()).total_seconds() / 3600.0
        if latest_age_hours > float(max_age_hours):
            return float("nan")
    x = rows["funding_rate"].tail(int(events))
    if len(x) < int(min_events):
        return float("nan")
    return float(x.mean())


def frozen_selection_model_compatible(previous_model: dict | None, current_model: dict) -> bool:
    if not previous_model:
        return False
    keys = ("selection_funding_hours", "min_selection_funding_hours", "max_active_pairs", "freeze_after_initial_selection")
    return all(previous_model.get(k) == current_model.get(k) for k in keys)


def select_carry_targets(trailing: dict[str, float], max_active: int,
                         previous_weights: dict[str, float] | None = None,
                         freeze_existing: bool = False) -> dict[str, float]:
    previous_weights = previous_weights or {}
    if freeze_existing and any(float(v) != 0.0 for v in previous_weights.values()):
        return {k: float(v) for k, v in previous_weights.items() if float(v) != 0.0}
    eligible = {k: float(v) for k, v in trailing.items() if np.isfinite(v) and float(v) > 0.0}
    chosen = sorted(eligible, key=eligible.get, reverse=True)[: int(max_active)]
    if not chosen:
        return {}
    weight = 1.0 / float(max_active)
    return {k: weight for k in chosen}


def _binance_book_cost(book: dict, side: str, target_notional: float) -> dict:
    levels = book.get("asks" if side == "buy" else "bids", [])
    bids = book.get("bids", [])
    asks = book.get("asks", [])
    if not levels or not bids or not asks:
        return {"cost_bps": None, "complete": False}
    best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
    mid = (best_bid + best_ask) / 2.0
    remaining = float(target_notional)
    quote_filled = 0.0
    base_qty = 0.0
    for px, size in levels:
        px, size = float(px), float(size)
        take = min(remaining, px * size)
        quote_filled += take
        base_qty += take / px
        remaining -= take
        if remaining <= 1e-9:
            break
    vwap = quote_filled / base_qty if base_qty > 0.0 else mid
    adverse = (vwap / mid - 1.0) if side == "buy" else (1.0 - vwap / mid)
    return {
        "mid": mid,
        "cost_bps": max(0.0, adverse) * 10_000.0,
        "complete": remaining <= 1e-9,
        "spread_bps": (best_ask / best_bid - 1.0) * 10_000.0,
        "filled_notional": max(0.0, quote_filled),
        "unfilled_notional": max(0.0, remaining),
    }


def entry_liquidity_snapshot(base: str, coin: str, target_notional: float) -> dict:
    response = requests.get(
        f"{BINANCE_SPOT}/depth", params={"symbol": binance_symbol(base), "limit": 100}, timeout=10
    )
    response.raise_for_status()
    spot_book = response.json()
    hl_book = _post({"type": "l2Book", "coin": coin})
    spot_buy = _binance_book_cost(spot_book, "buy", target_notional)
    perp_sell = _hl_book_cost(hl_book, "sell", target_notional)
    return {
        "target_notional": float(target_notional),
        "spot_mid": spot_buy.get("mid"),
        "spot_buy_cost_bps": spot_buy.get("cost_bps"),
        "spot_spread_bps": spot_buy.get("spread_bps"),
        "spot_complete": bool(spot_buy.get("complete")),
        "spot_unfilled_notional": float(spot_buy.get("unfilled_notional", 0.0)),
        "perp_sell_cost_bps": perp_sell.get("cost_bps"),
        "perp_spread_bps": perp_sell.get("spread_bps"),
        "perp_complete": bool(perp_sell.get("complete")),
        "entry_two_leg_cost_bps": float(spot_buy.get("cost_bps", 0.0) + perp_sell.get("cost_bps", 0.0)),
    }


def select_liquidity_margin_shadow_targets(
    trailing: dict[str, float],
    liquidity: dict[str, dict],
    forecasts: dict[str, dict],
    max_active: int,
    max_impact_bps: float = 25.0,
    require_cross_margin: bool = True,
    candidates: set[str] | None = None,
) -> dict[str, float]:
    """Ex ante shadow selection using public book capacity and margin-mode constraints."""
    eligible = {}
    for base, value in trailing.items():
        if candidates is not None and base not in candidates:
            continue
        row = liquidity.get(base) or {}
        meta = forecasts.get(base) or {}
        if not np.isfinite(value) or value <= 0.0 or row.get("error"):
            continue
        if require_cross_margin:
            if not meta.get("metadata_available"):
                continue
            if meta.get("only_isolated") or not cross_margin_verified(meta):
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


def select_net_capacity_shadow_targets(
    trailing: dict[str, float],
    liquidity: dict[str, dict],
    forecasts: dict[str, dict],
    max_active: int,
    *,
    max_impact_bps: float = 25.0,
    require_cross_margin: bool = True,
    holding_horizon_days: float = 90.0,
    safety_margin_annual: float = 0.01,
    leverage_cap: float = 5.0,
) -> tuple[dict[str, float], dict[str, dict]]:
    """Rank candidates by financing-, fee-, and displayed-impact-adjusted carry.

    Trailing funding is annualized from the hourly rate. Entry plus exit taker
    fees and the captured two-leg displayed impact are amortized over the
    ex ante holding horizon. This is a capacity screen, not a promise that the
    full size can be executed inside the visible book in production.
    """
    scores = {}
    for base, value in trailing.items():
        row = liquidity.get(base) or {}
        meta = forecasts.get(base) or {}
        if not np.isfinite(value) or value <= 0.0 or row.get("error"):
            continue
        if require_cross_margin:
            if not meta.get("metadata_available"):
                continue
            if meta.get("only_isolated") or not cross_margin_verified(meta):
                continue
        if not (row.get("spot_complete") and row.get("perp_complete")):
            continue
        impact = row.get("entry_two_leg_cost_bps")
        if impact is None or not np.isfinite(float(impact)):
            continue
        impact = float(impact)
        entry_impact_allowed = impact <= float(max_impact_bps)
        try:
            leverage = float(meta.get("max_leverage") or 1.0)
        except (TypeError, ValueError):
            leverage = 1.0
        leverage = max(1.0, min(leverage, float(leverage_cap)))
        margin_fraction = 1.0 / leverage
        funding_annual = float(value) * 24.0 * 365.0
        roundtrip_cost_bps = (
            2.0 * (float(FROZEN_BINANCE_HL_CONFIG["spot_cost_bps"]) + float(FROZEN_BINANCE_HL_CONFIG["perp_cost_bps"]))
            + 2.0 * impact
        )
        amortized_cost_annual = roundtrip_cost_bps / 10_000.0 * 365.0 / float(holding_horizon_days)
        financing_annual = float(FROZEN_BINANCE_HL_CONFIG["financing_annual_rate"]) * (1.0 + margin_fraction)
        net_annual = funding_annual - financing_annual - amortized_cost_annual - float(safety_margin_annual)
        scores[base] = {
            "net_carry_annual": net_annual,
            "trailing_funding_annual": funding_annual,
            "amortized_roundtrip_cost_annual": amortized_cost_annual,
            "financing_with_minimum_margin_annual": financing_annual,
            "entry_two_leg_cost_bps": impact,
            "entry_impact_allowed": entry_impact_allowed,
            "assumed_leverage": leverage,
        }
    positive = {
        base: row["net_carry_annual"]
        for base, row in scores.items()
        if row["net_carry_annual"] > 0.0 and row.get("entry_impact_allowed")
    }
    chosen = sorted(positive, key=positive.get, reverse=True)[: int(max_active)]
    weight = 1.0 / float(max_active)
    return {base: weight for base in chosen}, scores


def margin_metadata_state(meta: dict) -> str:
    """Causal contract metadata state: missing is not the same as ineligible."""
    if not meta or not meta.get("metadata_available"):
        return "missing"
    mode = " ".join(str(meta.get("margin_mode") or "").lower().split())
    if meta.get("only_isolated") or mode in {"nocross", "normal isolated", "strict isolated", "isolated-only", "isolated only"}:
        return "ineligible"
    if not cross_margin_verified(meta):
        return "missing"
    return "eligible"


def shadow_missing_input_streaks(decisions: list[dict], portfolio: str) -> dict[str, int]:
    """Count consecutive rows in which each symbol's model inputs were missing."""
    streaks = {}
    for base in BINANCE_HL_UNIVERSE:
        count = 0
        for rec in sorted(decisions, key=lambda x: pd.Timestamp(x["decision_boundary"]), reverse=True):
            shadow = rec.get(portfolio)
            if shadow is None:
                break
            if base in set((shadow.get("diagnostics") or {}).get("missing_input_symbols") or []):
                count += 1
            else:
                break
        streaks[base] = count
    return streaks


def select_margin_hardened_shadow_targets(
    trailing: dict[str, float],
    scores: dict[str, dict],
    forecasts: dict[str, dict],
    previous_weights: dict[str, float],
    missing_streaks: dict[str, int],
    max_active: int,
    *,
    exit_floor_annual: float = -0.01,
    max_missing_data_rows: int = 6,
) -> tuple[dict[str, float], dict]:
    """Low-turnover hysteresis overlay for net-carry scores.

    New entries still require positive fully costed carry and complete visible
    entry books. Existing positions are not exited merely because the latest
    input snapshot or entry-depth snapshot is missing: a missing measurement is
    not evidence that the position should be closed, and visible entry depth is
    not the same as executable exit depth. Positions exit on contract
    ineligibility, sufficiently negative net carry, nonpositive trailing
    funding, or persistent inability to monitor inputs.
    """
    weight = 1.0 / float(max_active)
    targets = {}
    diagnostics = {
        "missing_input_symbols": [],
        "kept_with_incomplete_current_score": [],
        "exited": {},
        "entry_scores": scores,
    }
    for base, previous_weight in sorted(previous_weights.items()):
        if previous_weight == 0.0:
            continue
        value = trailing.get(base, float("nan"))
        meta_state = margin_metadata_state(forecasts.get(base) or {})
        input_missing = not np.isfinite(value) or meta_state == "missing"
        if input_missing:
            diagnostics["missing_input_symbols"].append(base)
        streak = int((missing_streaks or {}).get(base, 0)) + (1 if input_missing else 0)
        score = scores.get(base)
        if meta_state == "ineligible":
            diagnostics["exited"][base] = "contract_ineligible"
            continue
        if input_missing and streak > int(max_missing_data_rows):
            diagnostics["exited"][base] = "persistent_missing_inputs"
            continue
        if np.isfinite(value) and value <= 0.0:
            diagnostics["exited"][base] = "nonpositive_trailing_funding"
            continue
        if score is not None and float(score.get("net_carry_annual", float("nan"))) < float(exit_floor_annual):
            diagnostics["exited"][base] = "below_exit_floor"
            continue
        targets[base] = weight
        if score is None:
            diagnostics["kept_with_incomplete_current_score"].append(base)

    positive = {
        base: float(row["net_carry_annual"])
        for base, row in scores.items()
        if base not in targets and margin_metadata_state(forecasts.get(base) or {}) == "eligible" and row.get("entry_impact_allowed", True) and row.get("net_carry_annual") is not None and float(row["net_carry_annual"]) > 0.0
    }
    for base in sorted(positive, key=positive.get, reverse=True):
        if len(targets) >= int(max_active):
            break
        targets[base] = weight
    return targets, diagnostics


def load_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def portfolio_weights(record: dict, portfolio: str = "primary") -> dict:
    if portfolio == "primary":
        return record.get("weights", {}) or {}
    if portfolio == "liquidity_shadow":
        return (record.get("liquidity_shadow", {}) or {}).get("weights", {}) or {}
    if portfolio == "net_capacity_shadow":
        return (record.get("net_capacity_shadow", {}) or {}).get("weights", {}) or {}
    if portfolio == "net_margin_hardened_shadow":
        return (record.get("net_margin_hardened_shadow", {}) or {}).get("weights", {}) or {}
    raise ValueError(f"unknown forward paper portfolio: {portfolio}")


def desired_panel_from_decisions(
    decisions: list[dict], index: pd.DatetimeIndex, base: str, portfolio: str = "primary"
) -> pd.Series:
    out = pd.Series(0.0, index=index)
    rows = sorted(
        (
            pd.Timestamp(rec["decision_boundary"]),
            rec.get("ts"),
            float(portfolio_weights(rec, portfolio).get(base, 0.0)),
        )
        for rec in decisions
    )
    lag = int(FROZEN_BINANCE_HL_CONFIG["execution_lag_bars"])
    for boundary, observed_raw, weight in rows:
        if observed_raw:
            # The immutable decision is only knowable when it is written, not at
            # the idealized candle boundary. The first possible replay fill is
            # therefore the first candle boundary after that observation. This
            # also makes old decisions robust when the replay bar length changes.
            observed = pd.Timestamp(observed_raw)
            if observed.tzinfo is not None:
                observed = observed.tz_convert(None)
            loc = index.searchsorted(observed, side="right")
        else:
            # Fallback for externally constructed rows without an observation
            # timestamp: preserve the conservative configured whole-bar delay.
            loc = index.searchsorted(boundary, side="left") + lag
        if loc < len(out):
            out.iloc[loc:] = weight
    return out


def _hourly_pair(spot: pd.DataFrame, perp: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    idx = spot.index.intersection(perp.index)
    pair = pd.DataFrame(index=idx)
    pair["close"] = pd.to_numeric(perp["c"].reindex(idx), errors="coerce")
    pair["close_spot"] = pd.to_numeric(spot["close"].reindex(idx), errors="coerce")
    fund = funding.copy()
    fund["time"] = pd.to_datetime(fund["time"])
    series = fund.set_index("time")["funding_rate"].astype(float)
    pair["funding"] = align_funding_to_candle_grid(series, pair.index)
    return pair.dropna()


def dividend_amounts_on_grid(index: pd.DatetimeIndex, events: list[dict] | None) -> np.ndarray:
    """Approximate bStock net reinvestment timing on the hourly replay grid."""
    amounts = np.zeros(len(index), dtype=np.float64)
    for event in events or []:
        if not event.get("special_funding_time"):
            continue
        ts = pd.Timestamp(event["special_funding_time"])
        loc = int(index.searchsorted(ts, side="left"))
        if 0 <= loc < len(index):
            amounts[loc] += float(event.get("cash_amount_usd", 0.0))
    return amounts


def merge_dividend_rows(existing: list[dict], fetched: list[dict]) -> list[dict]:
    rows = {}
    for row in existing + fetched:
        key = (row.get("symbol"), row.get("ex_date"))
        rows[key] = row
    return sorted(rows.values(), key=lambda x: (x.get("ex_date", ""), x.get("symbol", "")))


def refresh_dividend_archive(
    path: Path,
    symbols: list[str],
    now: datetime,
    fetcher=fetch_dividends,
    max_age_hours: float = 12.0,
) -> dict:
    """Refresh and merge public dividend events without discarding historical rows."""
    existing = []
    if path.exists():
        age_hours = (now.timestamp() - path.stat().st_mtime) / 3600.0
        if age_hours < float(max_age_hours):
            return {"refreshed": False, "rows": None, "age_hours": age_hours}
        for line in path.read_text().splitlines():
            if line.strip():
                existing.append(json.loads(line))
    start = (now - pd.Timedelta(days=45)).date()
    end = (now + pd.Timedelta(days=60)).date()
    fetched = []
    for symbol in symbols:
        fetched.extend(fetcher(symbol, start, end))
    rows = merge_dividend_rows(existing, fetched)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(path)
    return {"refreshed": True, "rows": len(rows), "age_hours": 0.0}


def portfolio_recorded(record: dict, portfolio: str = "primary") -> bool:
    """Whether a decision row was written after this portfolio definition existed."""
    if portfolio == "primary":
        return True
    if portfolio == "liquidity_shadow":
        return "liquidity_shadow" in record
    if portfolio == "net_capacity_shadow":
        return "net_capacity_shadow" in record
    if portfolio == "net_margin_hardened_shadow":
        return "net_margin_hardened_shadow" in record
    raise ValueError(f"unknown forward paper portfolio: {portfolio}")


def entry_book_impact_bps(decisions: list[dict], base: str, portfolio_name: str = "primary") -> tuple[float, float] | None:
    """Displayed-book entry impact recorded when a forward position first turned on.

    A partial visible book cannot establish the full-entry price. Returning a
    partial-fill average as if it priced the whole order would understate the
    unknown impact, so incomplete or missing book coverage yields ``None``.
    """
    previous = 0.0
    ordered = sorted(decisions, key=lambda rec: (pd.Timestamp(rec["decision_boundary"]), str(rec.get("ts") or "")))
    for rec in ordered:
        weight = float(portfolio_weights(rec, portfolio_name).get(base, 0.0))
        if previous == 0.0 and weight != 0.0:
            row = (rec.get("liquidity", {}) or {}).get(base, {}) or {}
            if row.get("spot_complete") is not True or row.get("perp_complete") is not True:
                return None
            spot = row.get("spot_buy_cost_bps")
            perp = row.get("perp_sell_cost_bps")
            if spot is None or perp is None or not np.isfinite(float(spot)) or not np.isfinite(float(perp)):
                return None
            return max(0.0, float(spot)), max(0.0, float(perp))
        previous = weight
    return 0.0, 0.0


def entry_margin_fraction(decisions: list[dict], base: str, portfolio_name: str = "primary") -> float:
    """Initial margin fraction implied by the first causal activation leverage."""
    previous = 0.0
    ordered = sorted(decisions, key=lambda rec: (pd.Timestamp(rec["decision_boundary"]), str(rec.get("ts") or "")))
    for rec in ordered:
        weight = float(portfolio_weights(rec, portfolio_name).get(base, 0.0))
        if previous == 0.0 and weight != 0.0:
            meta = (rec.get("funding_forecasts", {}) or {}).get(base, {}) or {}
            try:
                leverage = float(meta.get("max_leverage") or 1.0)
            except (TypeError, ValueError):
                leverage = 1.0
            if not np.isfinite(leverage) or leverage < 1.0:
                leverage = 1.0
            if portfolio_name in {"net_capacity_shadow", "net_margin_hardened_shadow"}:
                shadow = rec.get(portfolio_name, {}) or {}
                score = (shadow.get("scores", {}) or {}).get(base, {}) or {}
                config = NET_CAPACITY_SHADOW_CONFIG if portfolio_name == "net_capacity_shadow" else NET_MARGIN_HARDENED_SHADOW_CONFIG
                try:
                    recorded_leverage = float(score.get("assumed_leverage"))
                except (TypeError, ValueError):
                    recorded_leverage = float("nan")
                if np.isfinite(recorded_leverage) and recorded_leverage >= 1.0:
                    leverage = recorded_leverage
                else:
                    leverage = min(leverage, float(config["leverage_cap"]))
            return min(1.0, 1.0 / leverage)
        previous = weight
    return 0.0


def replay_forward_carry(decisions: list[dict], data_dir: Path, portfolio_name: str = "primary", include_book_impact: bool = False) -> dict:
    decisions = [rec for rec in decisions if portfolio_recorded(rec, portfolio_name)]
    if not decisions:
        return {}
    first_decision = min(pd.Timestamp(x["decision_boundary"]) for x in decisions)
    # Keep exactly one pre-boundary candle so the replay can execute at the
    # first decision boundary, then trim that warm-up row out of performance.
    first = first_decision - pd.Timedelta(hours=1)
    portfolio = None
    gross = None
    total_dividend_pnl = 0.0
    total_price_pnl = 0.0
    total_funding_pnl = 0.0
    total_cost_pnl = 0.0
    total_financing_pnl = 0.0
    dividend_events = load_dividend_events(data_dir.parent.parent / "binance_equity_dividend_events.jsonl")
    replay_symbols = sorted(set().union(*(set(portfolio_weights(rec, portfolio_name)) for rec in decisions)))
    for base in replay_symbols:
        coin = BINANCE_HL_UNIVERSE.get(base)
        if not coin:
            continue
        try:
            spot = pd.read_csv(data_dir / "binance" / f"{base.lower()}_binance_1h.csv")
            spot["date"] = pd.to_datetime(pd.to_numeric(spot["open_time"]), unit="ms")
            spot = spot.set_index("date")
            safe = coin.lower().replace(":", "_")
            perp = pd.read_csv(data_dir / "hl_candles" / f"{safe}_1h.csv")
            perp["date"] = pd.to_datetime(pd.to_numeric(perp["t"]), unit="ms")
            perp = perp.set_index("date")
            funding = pd.read_csv(data_dir / "hl_funding" / f"{safe}_funding.csv")
            pair = _hourly_pair(spot, perp, funding)
        except Exception:
            continue
        pair = pair[pair.index >= first]
        if len(pair) < 3:
            continue
        desired = desired_panel_from_decisions(decisions, pair.index, base, portfolio_name)
        spot_impact = perp_impact = 0.0
        if include_book_impact:
            impacts = entry_book_impact_bps(decisions, base, portfolio_name)
            if impacts is None:
                return {
                    "impact_pricing_complete": False,
                    "reason": "at least one active entry could not be filled within the captured visible book",
                }
            spot_impact, perp_impact = impacts
        res = replay_fixed_quantity_basis_carry(
            pair, desired, cost_bps_per_leg=None,
            spot_cost_bps=float(FROZEN_BINANCE_HL_CONFIG["spot_cost_bps"]) + spot_impact,
            perp_cost_bps=float(FROZEN_BINANCE_HL_CONFIG["perp_cost_bps"]) + perp_impact,
            return_series=True,
            bar_seconds=3600.0,
            bars_per_year=24.0 * 365.0,
            dividend_amounts=dividend_amounts_on_grid(pair.index, dividend_events.get(base)),
            halt_intervals=CORPORATE_ACTION_HALT_INTERVALS.get(base),
            financing_annual_rate=float(FROZEN_BINANCE_HL_CONFIG["financing_annual_rate"]) * (
                1.0 + entry_margin_fraction(decisions, base, portfolio_name)
            ),
        )
        total_dividend_pnl += float(res.get("dividend_pnl", 0.0))
        total_price_pnl += float(res.get("price_pnl", 0.0))
        total_funding_pnl += float(res.get("funding_pnl", 0.0))
        total_cost_pnl += float(res.get("cost_pnl", 0.0))
        total_financing_pnl += float(res.get("financing_pnl", 0.0))
        step = res["step_pnl"]
        step = step[step.index >= first_decision]
        active = desired.abs()
        active = active[active.index >= first_decision]
        portfolio = step if portfolio is None else portfolio.add(step, fill_value=0.0)
        gross = active if gross is None else gross.add(active, fill_value=0.0)
    if portfolio is None or not len(portfolio):
        return {}
    equity = 1.0 + portfolio.cumsum()
    std = float(portfolio.std())
    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "sharpe": float(portfolio.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "max_drawdown": float((equity.cummax() - equity).max()),
        "mean_gross_pair_notional": float(gross.mean()) if gross is not None else 0.0,
        "bars": int(len(portfolio)),
        "dividend_pnl": float(total_dividend_pnl),
        "price_pnl": float(total_price_pnl),
        "funding_pnl": float(total_funding_pnl),
        "cost_pnl": float(total_cost_pnl),
        "financing_pnl": float(total_financing_pnl),
        "impact_pricing_complete": True,
        "cost_model": "10bps Binance spot taker fee + 4.5bps Hyperliquid taker fee per entry/exit leg, optionally plus first-entry displayed-book impact symmetrically on exit; 3.5% annual financing/opportunity cost scaled by spot notional plus minimum activation-time initial margin, with no safety buffer; 70% net bStock dividends credited approximately",
    }


def seed_cache(out_dir: Path) -> None:
    """One-time copy of already downloaded public research panels into the forward cache."""
    cache = out_dir / "cache"
    for sub in ["binance", "hl_candles", "hl_funding"]:
        (cache / sub).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent / "artifacts"
    for base, coin in BINANCE_HL_UNIVERSE.items():
        src = root / "binance_bstock_candles" / f"{base.lower()}busdt_1h.csv"
        dst = cache / "binance" / f"{base.lower()}_binance_1h.csv"
        if src.exists() and not dst.exists():
            df = pd.read_csv(src)
            df.to_csv(dst, index=False)
        safe = coin.lower().replace(":", "_")
        src = root / "hyperliquid_candles" / f"{safe}_1h.csv"
        dst = cache / "hl_candles" / f"{safe}_1h.csv"
        if src.exists() and not dst.exists():
            pd.read_csv(src).to_csv(dst, index=False)
        src = root / "hyperliquid_funding" / f"{safe}_funding.csv"
        dst = cache / "hl_funding" / f"{safe}_funding.csv"
        if src.exists() and not dst.exists():
            pd.read_csv(src).to_csv(dst, index=False)


def corporate_action_warnings(
    actions_path: Path,
    active_symbols: list[str],
    observed_ts: datetime,
    max_age_days: float = 45.0,
) -> list[dict]:
    """Causally filter already-published Binance notices affecting active names.

    The warnings do not alter the frozen experiment; they preserve which material
    corporate-action risks were knowable when each immutable decision was written.
    """
    if not actions_path.exists():
        return []
    active = {x.upper() for x in active_symbols}
    observed = pd.Timestamp(observed_ts)
    if observed.tzinfo is None:
        observed = observed.tz_localize("UTC")
    else:
        observed = observed.tz_convert("UTC")
    rows = []
    for line in actions_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        symbols = sorted(set(row.get("symbols") or []) & active)
        # Notices often mention the underlying stock inside a leveraged product's
        # name (for example SNXX references SNDK). When the title names primary
        # symbols in parentheses, restrict the warning to those instruments.
        title_symbols = set(re.findall(r"\(([A-Z0-9]{2,6})\)", (row.get("title") or "").upper()))
        row_symbols = set(row.get("symbols") or [])
        primary_symbols = row_symbols & title_symbols
        if primary_symbols:
            symbols = sorted(set(symbols) & primary_symbols)
        if not symbols:
            continue
        if not row.get("published_at"):
            continue
        published = pd.Timestamp(row["published_at"])
        if published.tzinfo is None:
            published = published.tz_localize("UTC")
        else:
            published = published.tz_convert("UTC")
        if published > observed:
            continue
        if (observed - published).total_seconds() > max_age_days * 86400.0:
            continue
        title = row.get("title") or ""
        lowered = title.lower()
        kind = "split" if "split" in lowered else "distribution" if ("dividend" in lowered or "distribution" in lowered) else "corporate_action"
        rows.append({
            "kind": kind,
            "symbols": symbols,
            "title": title,
            "published_at": published.isoformat(),
            "article_code": row.get("code"),
        })
    rows.sort(key=lambda x: x["published_at"], reverse=True)
    return rows[:20]


def paper_cycle(cfg: Config, out_dir: Path, verbose: bool = True) -> dict:
    del cfg
    seed_cache(out_dir)
    data_dir = out_dir / "cache"
    decisions_path = out_dir / "binance_hl_carry_decisions.jsonl"
    status_path = out_dir / "binance_hl_carry_status.json"
    decisions = load_decisions(decisions_path)
    dividend_path = out_dir.parent / "binance_equity_dividend_events.jsonl"
    dividend_refresh = {"refreshed": False, "rows": None, "age_hours": None}
    dividend_error = None
    try:
        refresh_symbols = sorted(set(BINANCE_HL_UNIVERSE) | {"QQQ", "SOXS"})
        dividend_refresh = refresh_dividend_archive(dividend_path, refresh_symbols, datetime.now(timezone.utc))
    except Exception as exc:
        dividend_error = str(exc)[:200]

    pair_rows = {}
    funding_rows = {}
    errors = {}
    for base, coin in BINANCE_HL_UNIVERSE.items():
        try:
            spot, perp, funding = load_pair_caches(base, coin, data_dir)
            common = spot[["close"]].join(perp[["c"]], rsuffix="_hl", how="inner").dropna()
            if len(common):
                pair_rows[base] = common
                funding_rows[base] = funding
        except Exception as exc:
            errors[base] = str(exc)[:200]
    if not pair_rows:
        status = {"error": "no Binance/Hyperliquid pair candles", "errors": errors}
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=2))
        return status

    latest_open = min(v.index[-1] for v in pair_rows.values())
    boundary = pd.Timestamp(latest_open) + pd.Timedelta(hours=1)
    complete = sorted(base for base, df in pair_rows.items() if latest_open in df.index)
    age = datetime.now(timezone.utc).replace(tzinfo=None) - boundary
    fresh = age.total_seconds() <= float(FROZEN_BINANCE_HL_CONFIG["freshness_seconds"])
    decision_key = boundary.isoformat()
    have = any(x.get("decision_boundary") == decision_key for x in decisions)

    trailing = {}
    forecasts = {}
    if fresh and not have:
        meta_contexts = {}
        meta_info = {}
        specifications = {}
        try:
            meta, contexts = _post({"type": "metaAndAssetCtxs", "dex": "xyz"})
            meta_contexts = {u["name"]: contexts[i] for i, u in enumerate(meta["universe"])}
            meta_info = {u["name"]: u for u in meta["universe"]}
        except Exception as exc:
            errors["hl_context"] = str(exc)[:200]
        try:
            specifications = fetch_xyz_specification_index()
        except Exception as exc:
            errors["xyz_specifications"] = str(exc)[:200]
        for base in complete:
            funding = funding_rows[base]
            trailing[base] = trailing_settled_funding_mean(
                funding, boundary,
                events=int(FROZEN_BINANCE_HL_CONFIG["selection_funding_hours"]),
                min_events=int(FROZEN_BINANCE_HL_CONFIG["min_selection_funding_hours"]),
            )
            ctx = meta_contexts.get(BINANCE_HL_UNIVERSE[base], {})
            info = meta_info.get(BINANCE_HL_UNIVERSE[base], {})
            coin = BINANCE_HL_UNIVERSE[base]
            spec = specifications.get(coin, {})
            forecasts[base] = {
                "metadata_available": coin in meta_info,
                "specification_available": bool(spec),
                "forecast_funding_rate": None if ctx.get("funding") in (None, "") else float(ctx["funding"]),
                "oracle_price": None if ctx.get("oraclePx") in (None, "") else float(ctx["oraclePx"]),
                "mark_price": None if ctx.get("markPx") in (None, "") else float(ctx["markPx"]),
                "day_notional_volume": None if ctx.get("dayNtlVlm") in (None, "") else float(ctx["dayNtlVlm"]),
                "open_interest": None if ctx.get("openInterest") in (None, "") else float(ctx["openInterest"]),
                "max_leverage": info.get("maxLeverage"),
                "margin_table_id": info.get("marginTableId"),
                "only_isolated": info.get("onlyIsolated"),
                "margin_mode": spec.get("margin_mode", info.get("marginMode")),
                "discovery_bound": spec.get("discovery_bound"),
                "discovery_bound_resets": spec.get("discovery_bound_resets"),
                "funding_rate_multiplier": spec.get("funding_rate_multiplier"),
                "mark_clamp": spec.get("mark_clamp"),
                "estimated_maintenance_margin_rate": 0.5 / float(info.get("maxLeverage") or 1.0),
                "capital_note": "spot leg requires full notional off-venue; leverage does not imply portfolio-margin credit against Binance bStock collateral",
            }
        previous_weights = decisions[-1].get("weights", {}) if decisions else {}
        freeze_ok = frozen_selection_model_compatible(
            decisions[-1].get("model", {}) if decisions else {}, FROZEN_BINANCE_HL_CONFIG
        )
        if not freeze_ok:
            previous_weights = {}
        targets = select_carry_targets(
            trailing, int(FROZEN_BINANCE_HL_CONFIG["max_active_pairs"]),
            previous_weights=previous_weights,
            freeze_existing=bool(FROZEN_BINANCE_HL_CONFIG["freeze_after_initial_selection"]) and freeze_ok,
        )
        weights = {base: float(targets.get(base, 0.0)) for base in BINANCE_HL_UNIVERSE}
        liquidity = {}
        paper_equity = float(FROZEN_BINANCE_HL_CONFIG["paper_equity_usdt"])
        shadow_candidates = sorted(
            (base for base, value in trailing.items() if np.isfinite(value) and value > 0.0),
            key=lambda base: trailing[base], reverse=True,
        )[: int(LIQUIDITY_SHADOW_CONFIG["candidate_count"])]
        net_shadow_candidates = sorted(
            (base for base, value in trailing.items() if np.isfinite(value) and value > 0.0),
            key=lambda base: trailing[base], reverse=True,
        )[: int(NET_CAPACITY_SHADOW_CONFIG["candidate_count"])]
        liquidity_bases = sorted(
            set(shadow_candidates) | set(net_shadow_candidates) | {base for base, weight in targets.items() if weight != 0.0}
        )
        for base in liquidity_bases:
            try:
                liquidity[base] = entry_liquidity_snapshot(
                    base, BINANCE_HL_UNIVERSE[base],
                    paper_equity * float(LIQUIDITY_SHADOW_CONFIG["target_weight"]),
                )
            except Exception as exc:
                liquidity[base] = {"error": str(exc)[:200]}
            time.sleep(0.05)
        liquidity_shadow_targets = select_liquidity_margin_shadow_targets(
            trailing, liquidity, forecasts,
            int(FROZEN_BINANCE_HL_CONFIG["max_active_pairs"]),
            max_impact_bps=float(LIQUIDITY_SHADOW_CONFIG["max_entry_two_leg_impact_bps"]),
            require_cross_margin=bool(LIQUIDITY_SHADOW_CONFIG["require_cross_margin_perp"]),
            candidates=set(shadow_candidates),
        )
        net_capacity_targets, net_capacity_scores = select_net_capacity_shadow_targets(
            trailing, liquidity, forecasts,
            int(FROZEN_BINANCE_HL_CONFIG["max_active_pairs"]),
            max_impact_bps=float(NET_CAPACITY_SHADOW_CONFIG["max_entry_two_leg_impact_bps"]),
            require_cross_margin=bool(NET_CAPACITY_SHADOW_CONFIG["require_cross_margin_perp"]),
            holding_horizon_days=float(NET_CAPACITY_SHADOW_CONFIG["holding_horizon_days"]),
            safety_margin_annual=float(NET_CAPACITY_SHADOW_CONFIG["safety_margin_annual"]),
            leverage_cap=float(NET_CAPACITY_SHADOW_CONFIG["leverage_cap"]),
        )
        _, margin_hardened_scores = select_net_capacity_shadow_targets(
            trailing, liquidity, forecasts,
            int(FROZEN_BINANCE_HL_CONFIG["max_active_pairs"]),
            max_impact_bps=float(NET_MARGIN_HARDENED_SHADOW_CONFIG["max_entry_two_leg_impact_bps"]),
            require_cross_margin=bool(NET_MARGIN_HARDENED_SHADOW_CONFIG["require_cross_margin_perp"]),
            holding_horizon_days=float(NET_MARGIN_HARDENED_SHADOW_CONFIG["holding_horizon_days"]),
            safety_margin_annual=float(NET_MARGIN_HARDENED_SHADOW_CONFIG["safety_margin_annual"]),
            leverage_cap=float(NET_MARGIN_HARDENED_SHADOW_CONFIG["leverage_cap"]),
        )
        previous_margin_hardened = portfolio_weights(decisions[-1], "net_margin_hardened_shadow") if decisions and portfolio_recorded(decisions[-1], "net_margin_hardened_shadow") else {}
        margin_hardened_targets, margin_hardened_diagnostics = select_margin_hardened_shadow_targets(
            trailing,
            margin_hardened_scores,
            forecasts,
            previous_margin_hardened,
            shadow_missing_input_streaks(decisions, "net_margin_hardened_shadow"),
            int(FROZEN_BINANCE_HL_CONFIG["max_active_pairs"]),
            exit_floor_annual=float(NET_MARGIN_HARDENED_SHADOW_CONFIG["exit_floor_annual"]),
            max_missing_data_rows=int(NET_MARGIN_HARDENED_SHADOW_CONFIG["max_missing_data_rows"]),
        )
        observed_ts = datetime.now(timezone.utc)
        rec = {
            "decision_boundary": decision_key,
            "latest_candle_open": str(latest_open),
            "exchange": "Binance spot + Hyperliquid xyz perpetual",
            "instrument_type": "long tokenized-stock spot / short equity perpetual cross-venue hedge",
            "signal_source": "static 14-day realized Hyperliquid funding selection plus ex ante public market context",
            "universe": list(BINANCE_HL_UNIVERSE),
            "complete_pairs": complete,
            "weights": weights,
            "selection_trailing_funding": {k: None if not np.isfinite(v) else float(v) for k, v in trailing.items()},
            "funding_forecasts": forecasts,
            "liquidity": liquidity,
            "liquidity_shadow": {
                "config": dict(LIQUIDITY_SHADOW_CONFIG),
                "weights": {base: float(liquidity_shadow_targets.get(base, 0.0)) for base in BINANCE_HL_UNIVERSE},
                "caveat": "ex ante shadow only; not used for the frozen v1 paper position",
            },
            "net_capacity_shadow": {
                "config": dict(NET_CAPACITY_SHADOW_CONFIG),
                "weights": {base: float(net_capacity_targets.get(base, 0.0)) for base in BINANCE_HL_UNIVERSE},
                "scores": net_capacity_scores,
                "caveat": "ex ante capacity/financing-adjusted shadow only; visible-book impact is a point-in-time capacity diagnostic, not guaranteed executable depth",
            },
            "net_margin_hardened_shadow": {
                "config": dict(NET_MARGIN_HARDENED_SHADOW_CONFIG),
                "weights": {base: float(margin_hardened_targets.get(base, 0.0)) for base in BINANCE_HL_UNIVERSE},
                "scores": margin_hardened_scores,
                "diagnostics": margin_hardened_diagnostics,
                "caveat": "ex ante hysteresis/margin-hardened shadow only; missing inputs are carried for a limited number of rows, entry-book depth is not executable exit depth, and liquidation/top-up risk remains unresolved",
            },
            "corporate_action_warnings": corporate_action_warnings(
                out_dir.parent / "binance_corporate_actions_forward.jsonl",
                sorted(base for base, weight in weights.items() if weight != 0.0),
                observed_ts,
            ),
            "model": dict(FROZEN_BINANCE_HL_CONFIG),
            "validation_passed": False,
            "research_only": True,
            "caveat": "cross-venue prospective falsification only; not live-trading authorization",
            "ts": observed_ts.isoformat(),
        }
        decisions.append(rec)
        decisions_path.parent.mkdir(parents=True, exist_ok=True)
        with decisions_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if verbose:
            print(f"new Binance/HL carry decision @ {decision_key}: active={sum(1 for x in weights.values() if x != 0)}")

    replay = replay_forward_carry(decisions, data_dir) if decisions else {}
    replay_impact = replay_forward_carry(decisions, data_dir, include_book_impact=True) if decisions else {}
    liquidity_shadow_replay = replay_forward_carry(decisions, data_dir, "liquidity_shadow") if decisions else {}
    liquidity_shadow_replay_impact = replay_forward_carry(decisions, data_dir, "liquidity_shadow", include_book_impact=True) if decisions else {}
    net_capacity_replay = replay_forward_carry(decisions, data_dir, "net_capacity_shadow") if decisions else {}
    net_capacity_replay_impact = replay_forward_carry(decisions, data_dir, "net_capacity_shadow", include_book_impact=True) if decisions else {}
    margin_hardened_replay = replay_forward_carry(decisions, data_dir, "net_margin_hardened_shadow") if decisions else {}
    margin_hardened_replay_impact = replay_forward_carry(decisions, data_dir, "net_margin_hardened_shadow", include_book_impact=True) if decisions else {}
    status = {
        "as_of": decision_key,
        "data_fresh": bool(fresh),
        "n_decisions": len(decisions),
        "complete_pair_count": len(complete),
        "complete_pairs": complete,
        "errors": errors,
        "forward_replay": replay,
        "forward_replay_with_entry_book_impact": replay_impact,
        "liquidity_shadow_forward_replay": liquidity_shadow_replay,
        "liquidity_shadow_forward_replay_with_entry_book_impact": liquidity_shadow_replay_impact,
        "net_capacity_shadow_forward_replay": net_capacity_replay,
        "net_capacity_shadow_forward_replay_with_entry_book_impact": net_capacity_replay_impact,
        "net_margin_hardened_shadow_forward_replay": margin_hardened_replay,
        "net_margin_hardened_shadow_forward_replay_with_entry_book_impact": margin_hardened_replay_impact,
        "dividend_archive": {
            "path": str(dividend_path),
            "refresh": dividend_refresh,
            "error": dividend_error,
            "complete": dividend_error is None and dividend_path.exists(),
        },
        "validation_passed": False,
        "research_only": True,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2))
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--out-dir", default="artifacts/binance_hl_carry_paper")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=float, default=180.0)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    while True:
        try:
            status = paper_cycle(cfg, out_dir)
            print(json.dumps({"status": "ok", "as_of": status.get("as_of"), "fresh": status.get("data_fresh")}), flush=True)
        except Exception as exc:
            print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr, flush=True)
        if not args.loop:
            break
        time.sleep(max(5.0, float(args.sleep_secs)))


if __name__ == "__main__":
    main()
