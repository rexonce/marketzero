"""Append-only forward OKX/Hyperliquid equity-perp funding and liquidity recorder."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import (
    estimate_book_cost,
    fetch_funding_rate_snapshot,
    fetch_order_book_inst,
    fetch_position_tiers,
    fetch_swap_instrument,
    select_numeric_tier,
    swap_inst_id,
)

HL_INFO = "https://api.hyperliquid.xyz/info"
DEFAULT_MAP = {
    "AMDUSDT": "xyz:AMD", "CRCLUSDT": "xyz:CRCL", "GOOGLUSDT": "xyz:GOOGL",
    "INTCUSDT": "xyz:INTC", "LITEUSDT": "xyz:LITE", "MRVLUSDT": "xyz:MRVL",
    "MSTRUSDT": "xyz:MSTR", "MUUSDT": "xyz:MU", "NVDAUSDT": "xyz:NVDA",
    "SKHYUSDT": "xyz:SKHY", "SNDKUSDT": "xyz:SNDK", "SOXLUSDT": "xyz:SOXL",
    "SOXSUSDT": "xyz:SOXS", "SPCXUSDT": "xyz:SPCX", "TSLAUSDT": "xyz:TSLA",
}


def _post(payload: dict) -> dict | list:
    response = requests.post(HL_INFO, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def _okx_book_top(book: dict) -> dict:
    """Extract causal top-of-book prices from a raw OKX book snapshot."""
    bids = book.get("bids", []) or []
    asks = book.get("asks", []) or []
    if not bids or not asks:
        return {}
    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    if best_bid <= 0.0 or best_ask <= 0.0:
        return {}
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": (best_bid + best_ask) / 2.0,
        "spread_bps": (best_ask / best_bid - 1.0) * 10_000.0,
    }


def cross_basis_bps(okx_mid: float | None, hl_mid: float | None) -> float | None:
    """Hyperliquid-minus-OKX mid-price basis in basis points."""
    if okx_mid in (None, 0.0) or hl_mid is None:
        return None
    return (float(hl_mid) / float(okx_mid) - 1.0) * 10_000.0


def _latest_hl_funding(coin: str, lookback_ms: int = 6 * 3_600_000) -> dict:
    """Latest realized Hyperliquid funding row, kept inside the forward tape.

    The crossvenue replay otherwise depends on separately refreshed CSV archives;
    embedding the latest settlement makes each immutable snapshot self-contained.
    """
    now_ms = int(time.time() * 1000)
    try:
        rows = _post({"type": "fundingHistory", "coin": coin, "startTime": now_ms - int(lookback_ms), "endTime": now_ms})
        if not isinstance(rows, list):
            return {"hl_last_funding_error": "unexpected fundingHistory response"}
        valid = []
        for row in rows:
            try:
                ts = int(row["time"])
                rate = float(row["fundingRate"])
            except (KeyError, TypeError, ValueError):
                continue
            if ts <= now_ms:
                valid.append((ts, rate, row))
        if not valid:
            return {"hl_last_funding_error": "no realized funding rows in lookback"}
        ts, rate, row = sorted(valid)[-1]
        return {
            "hl_last_settled_funding_1h": rate,
            "hl_last_funding_time_ms": ts,
            "hl_last_funding_age_ms": now_ms - ts,
            "hl_last_funding_premium": None if row.get("premium") in (None, "") else float(row["premium"]),
        }
    except Exception as exc:  # noqa: BLE001 - realized-history failure must not erase market data
        return {"hl_last_funding_error": str(exc)[:200]}


def _hl_book_cost(book: dict, side: str, target_notional: float) -> dict:
    levels = book.get("levels", [[], []])
    rows = levels[1] if side == "buy" else levels[0]
    if not rows or not levels[0] or not levels[1]:
        return {"cost_bps": None, "complete": False}
    best_bid = float(levels[0][0]["px"])
    best_ask = float(levels[1][0]["px"])
    mid = (best_bid + best_ask) / 2.0
    remaining = float(target_notional)
    quote_filled = 0.0
    base_quantity = 0.0
    filled = 0.0
    for row in rows:
        px, sz = float(row["px"]), float(row["sz"])
        take_notional = min(remaining, px * sz)
        if take_notional > 0.0:
            quote_filled += take_notional
            base_quantity += take_notional / px
            filled += take_notional
            remaining -= take_notional
        if remaining <= 1e-9:
            break
    vwap = quote_filled / base_quantity if base_quantity > 0.0 else mid
    adverse = (vwap / mid - 1.0) if side == "buy" else (1.0 - vwap / mid)
    return {
        "cost_bps": max(0.0, adverse) * 10_000.0,
        "complete": remaining <= 1e-9,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread_bps": (best_ask / best_bid - 1.0) * 10_000.0,
        "filled_notional": max(0.0, filled),
        "unfilled_notional": max(0.0, remaining),
    }


def collect_crossvenue_snapshot(symbol_map: dict[str, str], target_notional: float,
                                pause_secs: float = 0.15) -> dict:
    meta, contexts = _post({"type": "metaAndAssetCtxs", "dex": "xyz"})
    hl_ctx = {u["name"]: contexts[i] for i, u in enumerate(meta["universe"])}
    hl_meta = {u["name"]: u for u in meta["universe"]}
    rows = []
    instruments = {}
    position_tiers = {}
    for okx_symbol, hl_coin in symbol_map.items():
        try:
            if okx_symbol not in instruments:
                instruments[okx_symbol] = fetch_swap_instrument(okx_symbol)
            if okx_symbol not in position_tiers:
                try:
                    position_tiers[okx_symbol] = (fetch_position_tiers(okx_symbol, "cross"), None)
                except Exception as exc:  # noqa: BLE001 - tier failure must not erase market data
                    position_tiers[okx_symbol] = ([], str(exc)[:200])
            tiers, tier_error = position_tiers[okx_symbol]
            ctval = float(instruments[okx_symbol].get("ctVal") or 1.0)
            okx_book = fetch_order_book_inst(swap_inst_id(okx_symbol), depth=20)
            okx_funding = fetch_funding_rate_snapshot(okx_symbol)
            hl_book = _post({"type":"l2Book", "coin": hl_coin})
            hl = hl_ctx.get(hl_coin, {})
            hl_spec = hl_meta.get(hl_coin, {})
            hl_last_funding = _latest_hl_funding(hl_coin)
            okx_buy = estimate_book_cost(okx_book, "buy", target_notional, ctval)
            okx_sell = estimate_book_cost(okx_book, "sell", target_notional, ctval)
            hl_buy = _hl_book_cost(hl_book, "buy", target_notional)
            hl_sell = _hl_book_cost(hl_book, "sell", target_notional)
            okx_top = _okx_book_top(okx_book)
            tier_quantity = (
                float(target_notional) / float(okx_top["mid"]) / ctval
                if okx_top.get("mid") not in (None, 0.0) else None
            )
            tier = select_numeric_tier(tiers, tier_quantity) if tier_quantity is not None else {}
            tier_max_size = tier.get("maxSz")
            if tier and tier_max_size not in (None, "") and float(tier_quantity) > float(tier_max_size):
                tier = {}
                if tier_error is None:
                    tier_error = "target quantity exceeds the highest published OKX margin tier"
            rows.append({
                "symbol": okx_symbol,
                "hl_coin": hl_coin,
                "okx_funding_8h": None if okx_funding.get("fundingRate") in (None, "") else float(okx_funding["fundingRate"]),
                "okx_next_funding_8h": None if okx_funding.get("nextFundingRate") in (None, "") else float(okx_funding["nextFundingRate"]),
                "okx_settled_funding_8h": (
                    float(okx_funding["settFundingRate"])
                    if okx_funding.get("settState") == "settled" and okx_funding.get("settFundingRate") not in (None, "")
                    else None
                ),
                "okx_settlement_state": okx_funding.get("settState"),
                "okx_current_premium": None if okx_funding.get("premium") in (None, "") else float(okx_funding["premium"]),
                "okx_funding_method": okx_funding.get("method"),
                "okx_funding_time_ms": okx_funding.get("fundingTime"),
                "okx_next_funding_time_ms": okx_funding.get("nextFundingTime"),
                "hl_funding_1h": None if hl.get("funding") in (None, "") else float(hl["funding"]),
                **hl_last_funding,
                "okx_hl_instant_spread_ann": (
                    float(okx_funding["fundingRate"]) * 3 * 365 - float(hl["funding"]) * 24 * 365
                    if okx_funding.get("fundingRate") not in (None, "") and hl.get("funding") not in (None, "") else None
                ),
                "hl_oracle": None if hl.get("oraclePx") in (None, "") else float(hl["oraclePx"]),
                "hl_mark": None if hl.get("markPx") in (None, "") else float(hl["markPx"]),
                "hl_day_notional_volume": None if hl.get("dayNtlVlm") in (None, "") else float(hl["dayNtlVlm"]),
                "hl_growth_mode": hl_spec.get("growthMode", "disabled"),
                "hl_deployer_fee_scale": None if hl_spec.get("deployerFeeScale") in (None, "") else float(hl_spec["deployerFeeScale"]),
                "hl_last_fee_scale_change_time": hl_spec.get("lastFeeScaleChangeTime"),
                "okx_best_bid": okx_top.get("best_bid"),
                "okx_best_ask": okx_top.get("best_ask"),
                "okx_mid": okx_top.get("mid"),
                "okx_spread_bps": okx_top.get("spread_bps"),
                "okx_cross_tier_quantity": tier_quantity,
                "okx_cross_margin_tier": tier.get("tier"),
                "okx_cross_imr": None if tier.get("imr") in (None, "") else float(tier["imr"]),
                "okx_cross_mmr": None if tier.get("mmr") in (None, "") else float(tier["mmr"]),
                "okx_cross_max_leverage": None if tier.get("maxLever") in (None, "") else float(tier["maxLever"]),
                "okx_cross_tier_max_size": None if tier.get("maxSz") in (None, "") else float(tier["maxSz"]),
                "okx_cross_tier_error": tier_error,
                "hl_best_bid": hl_buy.get("best_bid"),
                "hl_best_ask": hl_buy.get("best_ask"),
                "hl_mid": hl_buy.get("mid"),
                "cross_basis_bps": cross_basis_bps(okx_top.get("mid"), hl_buy.get("mid")),
                "okx_buy_cost_bps": okx_buy.get("cost_bps"),
                "okx_sell_cost_bps": okx_sell.get("cost_bps"),
                "okx_buy_complete": bool(okx_buy.get("complete")),
                "okx_sell_complete": bool(okx_sell.get("complete")),
                "hl_buy_cost_bps": hl_buy.get("cost_bps"),
                "hl_sell_cost_bps": hl_sell.get("cost_bps"),
                "hl_buy_complete": bool(hl_buy.get("complete")),
                "hl_sell_complete": bool(hl_sell.get("complete")),
                "hl_spread_bps": hl_buy.get("spread_bps"),
            })
        except Exception as exc:  # noqa: BLE001 - preserve the rest of the panel
            rows.append({"symbol": okx_symbol, "hl_coin": hl_coin, "error": str(exc)})
        time.sleep(max(0.0, float(pause_secs)))
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "target_notional": float(target_notional),
        "caveat": "public snapshots only; funding nowcasts are not realized settlements, books exclude hidden liquidity/queue position, and margin tiers are current public tiers rather than a historical point-in-time table",
        "assets": rows,
    }


def append_snapshot(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/crossvenue_perp_metrics_5m.jsonl")
    ap.add_argument("--target-notional", type=float, default=10000.0)
    ap.add_argument("--interval-secs", type=float, default=300.0)
    ap.add_argument("--pause-secs", type=float, default=0.15)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    while True:
        started = time.time()
        try:
            snap = collect_crossvenue_snapshot(DEFAULT_MAP, args.target_notional, pause_secs=args.pause_secs)
        except Exception as exc:  # noqa: BLE001 - a shared API timeout must not stop the recorder
            snap = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "target_notional": float(args.target_notional),
                "error": str(exc),
                "assets": [],
            }
        append_snapshot(out, snap)
        print(json.dumps({"ts": snap["ts"], "n_ok": sum("error" not in x for x in snap["assets"])}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
