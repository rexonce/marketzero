"""Download public historical OKX realized funding rates for research comparison."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import fetch_funding_history_since


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True, help="comma-separated Binance-style symbols")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--out-dir", default="artifacts/okx_funding")
    ap.add_argument("--pause-secs", type=float, default=0.08)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sym in args.symbols.split(","):
        df = fetch_funding_history_since(sym, args.start, pause_secs=args.pause_secs)
        if not len(df):
            print(f"{sym}: no rows", flush=True)
            continue
        path = out / f"{sym.lower()}_funding.csv"
        df.to_csv(path, index=False)
        print(f"{sym}: {len(df)} rows {df.iloc[0]['calc_time']}..{df.iloc[-1]['calc_time']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
