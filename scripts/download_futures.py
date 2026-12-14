"""Download/update public Binance USD-M futures kline caches."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.futures_data import load_point_in_time_futures_universe
from marketzero.pit_crypto import DEFAULT_PIT_CRYPTO_UNIVERSE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=None, help="comma-separated symbols; default PIT crypto universe")
    ap.add_argument("--interval", default="4h")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--cache-dir", default="data/futures_um")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    symbols = args.symbols.split(",") if args.symbols else DEFAULT_PIT_CRYPTO_UNIVERSE
    tic = time.time()
    u = load_point_in_time_futures_universe(
        symbols=symbols, interval=args.interval, start=args.start,
        cache_dir=args.cache_dir, workers=args.workers,
    )
    active = u.active.sum(axis=1) if u.active is not None else []
    print(
        f"loaded {u.n_assets}x{u.n_bars} through {u.dates[-1]}; "
        f"active count min/max={active.min()}/{active.max()} ({time.time() - tic:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
