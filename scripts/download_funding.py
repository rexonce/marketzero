"""Download/update public Binance USD-M funding-rate caches."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.futures_data import load_funding_rates
from marketzero.pit_crypto import DEFAULT_PIT_CRYPTO_UNIVERSE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=None, help="comma-separated symbols; default PIT crypto universe")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--cache-dir", default="data/futures_funding")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    symbols = args.symbols.split(",") if args.symbols else DEFAULT_PIT_CRYPTO_UNIVERSE
    for sym in symbols:
        tic = time.time()
        df = load_funding_rates(sym, args.start, args.cache_dir, workers=args.workers)
        end = df["calc_time"].max() if len(df) else None
        print(f"{sym}: {len(df)} rows through {end} ({time.time() - tic:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
