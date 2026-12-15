"""Download OKX minute-scale premium-index history for funding reconstruction."""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import fetch_premium_history
from scripts.xstock_basis_paper import XSTOCK_BASIS_UNIVERSE


def download_symbol(symbol: str, out_dir: Path, start: pd.Timestamp,
                    pause_secs: float = 0.5, max_pages: int = 5000) -> dict:
    """Backward-download one symbol to `start`, resuming from an existing parquet."""
    path = out_dir / f"{symbol.lower()}_premium.parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    cursor = None
    if path.exists():
        old = pd.read_parquet(path)
        frames.append(old)
        cursor = int(pd.Timestamp(old["calc_time"].min()).value // 1_000_000)
    pages = 0
    while pages < int(max_pages):
        try:
            page = fetch_premium_history(symbol, limit=100, after_ms=cursor)
        except Exception:
            time.sleep(1.0)
            page = fetch_premium_history(symbol, limit=100, after_ms=cursor)
        if not len(page):
            break
        frames.append(page)
        pages += 1
        oldest = pd.Timestamp(page["calc_time"].iloc[0])
        if pages % 20 == 0:
            merged = pd.concat(frames).drop_duplicates("calc_time").sort_values("calc_time")
            merged.to_parquet(path, index=False)
        if oldest <= start or len(page) < 100:
            break
        cursor = int(oldest.value // 1_000_000)
        time.sleep(max(0.0, float(pause_secs)))
    if not frames:
        return {"symbol": symbol, "rows": 0, "pages": pages}
    merged = pd.concat(frames).drop_duplicates("calc_time").sort_values("calc_time")
    merged = merged[pd.to_datetime(merged["calc_time"]) >= start]
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(path, index=False)
    return {
        "symbol": symbol,
        "rows": int(len(merged)),
        "pages": int(pages),
        "oldest": str(merged["calc_time"].min()) if len(merged) else None,
        "path": str(path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(XSTOCK_BASIS_UNIVERSE))
    ap.add_argument("--start", default="2026-10-15")
    ap.add_argument("--out-dir", default="artifacts/okx_premium_history")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pause-secs", type=float, default=0.5)
    args = ap.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    start = pd.Timestamp(args.start)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = [pool.submit(download_symbol, s, out_dir, start, args.pause_secs) for s in symbols]
        for fut in as_completed(futures):
            result = fut.result()
            results.append(result)
            print(result, flush=True)
    return 0 if any(x["rows"] for x in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
