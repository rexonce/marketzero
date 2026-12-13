"""Alpha-pool signal: what does the validated factor pool say TODAY?

Loads a discovered AlphaPool JSON, refreshes the equity data tail, evaluates
the composite factor causally at the latest bar, and prints the target book:
which names to overweight and underweight, in plain language.

Paper-research output only -- no order execution exists in this repo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.alpha_search import (
    AlphaPool,
    extract_base_panels,
    signal_to_weights,
)
from marketzero.config import Config
from marketzero.equities import load_equity_universe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, help="AlphaPool JSON path")
    ap.add_argument("--config", default="configs/equities_us_wide.yaml")
    ap.add_argument("--top", type=int, default=8, help="names shown per side")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    pool_path = cfg.resolved_path(args.pool)
    pool = AlphaPool.load_json(pool_path)
    symbols = list(cfg.data_universe)
    universe = load_equity_universe(
        symbols=symbols,
        start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
        warn_survivorship=False,
    )

    panels = extract_base_panels(universe)
    comp = pool.composite_signal(panels)          # (T, N) causal
    last = comp[-1]                               # signal at latest close
    w = signal_to_weights(last, long_only=False)  # dollar-neutral unit gross
    w_lo = signal_to_weights(last, long_only=True)

    date = universe.dates[-1]
    print("=" * 64)
    print(f"  ALPHA-POOL SIGNAL   [{date}]   universe: {universe.n_assets} names")
    print("=" * 64)
    print(f"  pool: {len(pool)} factors | OOS validation: "
          f"IC {pool.val_metrics.ic_mean:+.4f}, SR {pool.val_metrics.net_sharpe:+.2f}"
          if pool.val_metrics else f"  pool: {len(pool)} factors")

    order = np.argsort(-last)
    print(f"\n  TOP {args.top} OVERWEIGHT (long side of the book):")
    gross_long = 0.0
    for i in order[:args.top]:
        if w[i] <= 0:
            break
        gross_long += w[i]
        print(f"    {symbols[i]:6} w={w[i]:+.3f}  signal={last[i]:+.3f}")
    print(f"\n  TOP {args.top} UNDERWEIGHT/SHORT side:")
    for i in order[-args.top:]:
        if w[i] >= 0:
            break
        print(f"    {symbols[i]:6} w={w[i]:+.3f}  signal={last[i]:+.3f}")

    print("\n  LONG-ONLY projection (if no shorting available):")
    lo_order = np.argsort(-w_lo)
    for i in lo_order[:args.top]:
        if w_lo[i] <= 0.001:
            break
        print(f"    {symbols[i]:6} w={w_lo[i]:.3f}")

    print("\n  Notes:")
    print("   - dollar-neutral book: longs fund shorts, net market exposure ~0")
    print("   - signal refreshes daily after close; turnover is low by design")
    print("   - PAPER research output. No order execution exists in this repo.")
    print("   - validation was a single purged split on mega-caps; treat as")
    print("     hypothesis under forward-test, not as proven alpha")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
