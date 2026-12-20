"""Append-only forward snapshot recorder for all Hyperliquid xyz equity/commodity contexts."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

HL_INFO = "https://api.hyperliquid.xyz/info"


def finite_or_none(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


def normalize_context(asset: dict, context: dict) -> dict:
    impact = context.get("impactPxs") or [None, None]
    return {
        "coin": asset.get("name"),
        "size_decimals": asset.get("szDecimals"),
        "max_leverage": asset.get("maxLeverage"),
        "margin_table_id": asset.get("marginTableId"),
        "margin_mode": asset.get("marginMode"),
        "only_isolated": bool(asset.get("onlyIsolated", False)),
        "funding_1h": finite_or_none(context.get("funding")),
        "premium": finite_or_none(context.get("premium")),
        "oracle_price": finite_or_none(context.get("oraclePx")),
        "mark_price": finite_or_none(context.get("markPx")),
        "mid_price": finite_or_none(context.get("midPx")),
        "impact_bid": finite_or_none(impact[0] if len(impact) > 0 else None),
        "impact_ask": finite_or_none(impact[1] if len(impact) > 1 else None),
        "open_interest": finite_or_none(context.get("openInterest")),
        "day_notional_volume": finite_or_none(context.get("dayNtlVlm")),
        "day_base_volume": finite_or_none(context.get("dayBaseVlm")),
        "previous_day_price": finite_or_none(context.get("prevDayPx")),
    }


def collect_xyz_contexts(timeout: float = 10.0) -> dict:
    response = requests.post(HL_INFO, json={"type": "metaAndAssetCtxs", "dex": "xyz"}, timeout=timeout)
    response.raise_for_status()
    meta, contexts = response.json()
    rows = []
    for asset, context in zip(meta.get("universe", []), contexts):
        rows.append(normalize_context(asset, context))
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "venue": "hyperliquid",
        "dex": "xyz",
        "source": "public metaAndAssetCtxs API",
        "caveat": "public venue snapshot only; no external spot oracle, corporate-action finality, executable depth, or transfer-cost validation",
        "assets": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/hyperliquid_xyz_metrics_1m.jsonl")
    parser.add_argument("--interval-secs", type=float, default=60.0)
    parser.add_argument("--timeout-secs", type=float, default=10.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.timeout_secs <= 0:
        parser.error("--timeout-secs must be positive")
    if args.interval_secs <= 0:
        parser.error("--interval-secs must be positive")
    out = Path(args.out)
    while True:
        started = time.time()
        try:
            snapshot = collect_xyz_contexts(timeout=args.timeout_secs)
        except Exception as exc:  # noqa: BLE001 - continuous forward capture must survive transient venue failures
            if args.once:
                raise
            snapshot = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "venue": "hyperliquid",
                "dex": "xyz",
                "source": "public metaAndAssetCtxs API",
                "error": str(exc)[:300],
                "assets": [],
            }
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(snapshot) + "\n")
        print(json.dumps({"ts": snapshot["ts"], "assets": len(snapshot["assets"])}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
