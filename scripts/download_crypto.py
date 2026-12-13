"""Download/refresh the Binance crypto universe cache (resumable, incremental)."""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", default="4h")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--cache-dir", default="data/crypto")
    ap.add_argument("--min-history-frac", type=float, default=0.65)
    args = ap.parse_args()

    u = load_crypto_universe(
        DEFAULT_CRYPTO_UNIVERSE,
        interval=args.interval,
        start=args.start,
        cache_dir=args.cache_dir,
        min_history_frac=args.min_history_frac,
        progress=True,
    )
    print(f"CRYPTO UNIVERSE READY: {u.n_bars} bars x {u.n_assets} assets")
    print(f"range: {u.dates[0]} .. {u.dates[-1]}")
    print(f"symbols: {u.symbols}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
