"""Maintain forward candle caches around announced corporate-action symbols."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import (
    fetch_all_corporate_actions,
    update_okx_klines_cache,
    update_xstock_klines_cache,
)


def event_symbols(events: list[dict]) -> list[str]:
    return sorted({str(x.get("underlying", "")).upper() for x in events if x.get("underlying")})


def update_event_candles(symbols: list[str], cache_dir: Path, pause_secs: float = 0.1) -> dict:
    rows = {}
    for symbol in symbols:
        full = symbol if symbol.endswith("USDT") else f"{symbol}USDT"
        item = {}
        for kind, func in [("perp", update_okx_klines_cache), ("xstock", update_xstock_klines_cache)]:
            for adjust in [None, "forward"]:
                key = kind if adjust is None else f"{kind}_forward"
                try:
                    df = func(full, cache_dir / key, bar="1H", limit=20, adjust=adjust)
                    item[key] = {"rows": int(len(df)), "latest": str(df.index.max())}
                except Exception as exc:  # noqa: BLE001 - keep other instruments updating
                    item[key] = {"error": str(exc)}
                time.sleep(max(0.0, float(pause_secs)))
        rows[symbol] = item
    return rows


def append_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(state) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="artifacts/corporate_action_candles")
    ap.add_argument("--state-out", default="artifacts/corporate_action_candles_state.jsonl")
    ap.add_argument("--interval-secs", type=float, default=900.0)
    ap.add_argument("--pause-secs", type=float, default=0.1)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    state_out = Path(args.state_out)
    while True:
        try:
            symbols = event_symbols(fetch_all_corporate_actions())
            rows = update_event_candles(symbols, cache_dir, pause_secs=args.pause_secs)
            state = {"ts": datetime.now(timezone.utc).isoformat(), "symbols": symbols, "rows": rows}
        except Exception as exc:  # noqa: BLE001 - keep recorder alive through transient API failures
            state = {"ts": datetime.now(timezone.utc).isoformat(), "error": str(exc)}
        append_state(state_out, state)
        print(json.dumps({"ts": state["ts"], "symbols": len(state.get("symbols", []))}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
