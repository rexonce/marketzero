"""Append-only multi-scale Binance bStock / Hyperliquid book liquidity recorder."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.binance_hl_carry_paper import (
    BINANCE_HL_UNIVERSE,
    BINANCE_SPOT,
    _binance_book_cost,
    _hl_book_cost,
    _post,
    binance_symbol,
)


def hl_coin_for_base(base: str) -> str:
    """Map validated carry-universe names explicitly and default other bStocks to xyz."""
    return BINANCE_HL_UNIVERSE.get(base.upper(), f"xyz:{base.upper()}")


def combined_two_leg_cost(spot_cost, perp_cost) -> float | None:
    """Preserve partial-depth rows instead of treating an unavailable venue as free."""
    if spot_cost is None or perp_cost is None:
        return None
    try:
        return float(spot_cost) + float(perp_cost)
    except (TypeError, ValueError):
        return None


def collect_binance_hl_liquidity(
    symbols: list[str],
    target_notionals: list[float],
    pause_secs: float = 0.2,
) -> dict:
    rows = []
    for base in symbols:
        coin = hl_coin_for_base(base)
        try:
            response = requests.get(
                f"{BINANCE_SPOT}/depth", params={"symbol": binance_symbol(base), "limit": 100}, timeout=10,
            )
            response.raise_for_status()
            spot_book = response.json()
            hl_book = _post({"type": "l2Book", "coin": coin})
            impact = {}
            for target in target_notionals:
                spot_entry = _binance_book_cost(spot_book, "buy", target)
                perp_entry = _hl_book_cost(hl_book, "sell", target)
                spot_exit = _binance_book_cost(spot_book, "sell", target)
                perp_exit = _hl_book_cost(hl_book, "buy", target)
                impact[str(float(target))] = {
                    "target_notional": float(target),
                    "spot_buy_cost_bps": spot_entry.get("cost_bps"),
                    "perp_sell_cost_bps": perp_entry.get("cost_bps"),
                    "two_leg_impact_bps": combined_two_leg_cost(spot_entry.get("cost_bps"), perp_entry.get("cost_bps")),
                    "spot_sell_cost_bps": spot_exit.get("cost_bps"),
                    "perp_buy_cost_bps": perp_exit.get("cost_bps"),
                    "exit_two_leg_impact_bps": combined_two_leg_cost(spot_exit.get("cost_bps"), perp_exit.get("cost_bps")),
                    "spot_buy_complete": bool(spot_entry.get("complete")),
                    "perp_sell_complete": bool(perp_entry.get("complete")),
                    "spot_sell_complete": bool(spot_exit.get("complete")),
                    "perp_buy_complete": bool(perp_exit.get("complete")),
                    "spot_complete": bool(spot_entry.get("complete") and spot_exit.get("complete")),
                    "perp_complete": bool(perp_entry.get("complete") and perp_exit.get("complete")),
                    "spot_filled_notional": min(float(spot_entry.get("filled_notional") or 0.0), float(spot_exit.get("filled_notional") or 0.0)),
                    "perp_filled_notional": min(float(perp_entry.get("filled_notional") or 0.0), float(perp_exit.get("filled_notional") or 0.0)),
                    "spot_unfilled_notional": max(float(spot_entry.get("unfilled_notional") or 0.0), float(spot_exit.get("unfilled_notional") or 0.0)),
                    "perp_unfilled_notional": max(float(perp_entry.get("unfilled_notional") or 0.0), float(perp_exit.get("unfilled_notional") or 0.0)),
                }
            base_row = {"symbol": base, "coin": coin, "impact_by_target": impact}
            first = impact[str(float(target_notionals[0]))]
            base_row.update({
                "two_leg_impact_bps": first["two_leg_impact_bps"],
                "spot_complete": first["spot_complete"],
                "perp_complete": first["perp_complete"],
            })
            rows.append(base_row)
        except Exception as exc:  # noqa: BLE001 - preserve the rest of the panel
            rows.append({"symbol": base, "coin": coin, "error": str(exc)})
        time.sleep(max(0.0, float(pause_secs)))
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "target_notionals": [float(x) for x in target_notionals],
        "caveat": "displayed public two-venue book snapshot only; excludes fees, hidden liquidity, transfer latency, oracle risk, and adverse selection",
        "assets": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(BINANCE_HL_UNIVERSE))
    ap.add_argument("--target-notionals", default="12500,25000,62500,125000")
    ap.add_argument("--out", default="artifacts/binance_hl_liquidity_5m.jsonl")
    ap.add_argument("--interval-secs", type=float, default=300.0)
    ap.add_argument("--pause-secs", type=float, default=0.2)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    targets = [float(x.strip()) for x in args.target_notionals.split(",") if x.strip()]
    out = Path(args.out)
    while True:
        started = time.time()
        snap = collect_binance_hl_liquidity(symbols, targets, pause_secs=args.pause_secs)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap) + "\n")
        print(json.dumps({"ts": snap["ts"], "n_ok": sum("error" not in x for x in snap["assets"])}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
