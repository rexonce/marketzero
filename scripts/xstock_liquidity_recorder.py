"""Append-only forward xstock spot/perp liquidity recorder."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import (
    estimate_book_cost,
    fetch_funding_rate_snapshot,
    fetch_order_book_inst,
    fetch_swap_instrument,
    swap_inst_id,
    xstock_inst_id,
)
from scripts.xstock_basis_paper import XSTOCK_BASIS_UNIVERSE


def collect_xstock_liquidity(symbols: list[str], target_notional: float,
                             pause_secs: float = 0.2,
                             target_notionals: list[float] | None = None) -> dict:
    rows = []
    instruments = {}
    targets = [float(target_notional)] if target_notionals is None else [float(x) for x in target_notionals]
    if float(target_notional) not in targets:
        targets.insert(0, float(target_notional))
    for symbol in symbols:
        try:
            if symbol not in instruments:
                instruments[symbol] = fetch_swap_instrument(symbol)
            ctval = float(instruments[symbol].get("ctVal") or 1.0)
            spot_book = fetch_order_book_inst(xstock_inst_id(symbol), depth=20)
            perp_book = fetch_order_book_inst(swap_inst_id(symbol), depth=20)
            estimates = {}
            for target in targets:
                spot_est = estimate_book_cost(spot_book, "buy", target, 1.0)
                perp_est = estimate_book_cost(perp_book, "sell", target, ctval)
                estimates[target] = (spot_est, perp_est)
            spot, perp = estimates[float(target_notional)]
            impact_by_target = {}
            for target, (spot_est, perp_est) in estimates.items():
                impact_by_target[str(target)] = {
                    "target_notional": float(target),
                    "spot_buy_cost_bps": spot_est.get("cost_bps"),
                    "perp_sell_cost_bps": perp_est.get("cost_bps"),
                    "two_leg_impact_bps": float(spot_est.get("cost_bps", 0.0) + perp_est.get("cost_bps", 0.0)),
                    "spot_complete": bool(spot_est.get("complete")),
                    "perp_complete": bool(perp_est.get("complete")),
                    "spot_filled_notional": spot_est.get("filled_notional"),
                    "perp_filled_notional": perp_est.get("filled_notional"),
                    "spot_unfilled_notional": spot_est.get("unfilled_notional"),
                    "perp_unfilled_notional": perp_est.get("unfilled_notional"),
                }
            funding = fetch_funding_rate_snapshot(symbol)
            rows.append({
                "symbol": symbol,
                "spot_mid": spot.get("mid"),
                "perp_mid": perp.get("mid"),
                "spot_spread_bps": spot.get("spread_bps"),
                "perp_spread_bps": perp.get("spread_bps"),
                "spot_buy_cost_bps": spot.get("cost_bps"),
                "perp_sell_cost_bps": perp.get("cost_bps"),
                "two_leg_impact_bps": float(spot.get("cost_bps", 0.0) + perp.get("cost_bps", 0.0)),
                "spot_complete": bool(spot.get("complete")),
                "perp_complete": bool(perp.get("complete")),
                "spot_filled_notional": spot.get("filled_notional"),
                "perp_filled_notional": perp.get("filled_notional"),
                "spot_unfilled_notional": spot.get("unfilled_notional"),
                "perp_unfilled_notional": perp.get("unfilled_notional"),
                "impact_by_target": impact_by_target,
                "forecast_funding_rate": None if funding.get("fundingRate") in (None, "") else float(funding["fundingRate"]),
                "funding_time": funding.get("fundingTime"),
                "book_ts": max(int(spot_book.get("ts", 0)), int(perp_book.get("ts", 0))),
            })
        except Exception as exc:  # noqa: BLE001 - preserve the rest of the panel
            rows.append({"symbol": symbol, "error": str(exc)})
        time.sleep(max(0.0, float(pause_secs)))
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "target_notional": float(target_notional),
        "target_notionals": targets,
        "caveat": "displayed public book snapshot only; excludes fees, hidden liquidity, queue position, and adverse selection",
        "assets": rows,
    }


def append_snapshot(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(XSTOCK_BASIS_UNIVERSE))
    ap.add_argument("--target-notional", type=float, default=12500.0)
    ap.add_argument("--target-notionals", default="12500,25000,62500,125000")
    ap.add_argument("--out", default="artifacts/xstock_liquidity_5m.jsonl")
    ap.add_argument("--interval-secs", type=float, default=300.0)
    ap.add_argument("--pause-secs", type=float, default=0.2)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    out = Path(args.out)
    while True:
        started = time.time()
        extra_targets = [float(x.strip()) for x in args.target_notionals.split(",") if x.strip()]
        snap = collect_xstock_liquidity(symbols, args.target_notional, pause_secs=args.pause_secs, target_notionals=extra_targets)
        append_snapshot(out, snap)
        print(json.dumps({"ts": snap["ts"], "n_ok": sum("error" not in x for x in snap["assets"])}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
