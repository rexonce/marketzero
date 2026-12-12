"""Unified dataset loader: one entry point for daily and intraday pipelines.

Daily (1d) uses the Yahoo/cached path exactly as before. Intraday timeframes
use Binance klines with causal multi-timeframe fusion: the base timeframe is
enriched with context features from higher timeframes (15m <- 1h,4h;
1h <- 4h,1d; 4h <- 1d).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import compute_features, load_daily
from .intraday import TF_MINUTES, load_intraday
from .multitf import fused_features

# which higher timeframes enrich each base timeframe
HTF_MAP = {"15m": ["1h", "4h"], "1h": ["4h", "1d"], "4h": ["1d"]}

SYMBOL_MAP = {"BTC-USD": "BTCUSDT", "BTCUSDT": "BTCUSDT"}


def load_market_data(cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, str]:
    """Returns (ohlcv_df, features, log_returns, source_tag) for cfg.data_timeframe."""
    tf = getattr(cfg, "data_timeframe", "1d")
    if tf not in TF_MINUTES:
        raise ValueError(f"unknown data_timeframe {tf!r}")
    if tf == "1d":
        df, source = load_daily(
            cfg.data_symbol, cfg.data_start,
            cfg.resolved_path(cfg.data_cache),
            force_synthetic=cfg.data_force_synthetic,
            synthetic_days=cfg.data_synthetic_days,
            synthetic_seed=cfg.data_synthetic_seed,
        )
        feats, logret = compute_features(df, cfg.feat_window)
        return df, feats, logret, source

    symbol = SYMBOL_MAP.get(cfg.data_symbol, cfg.data_symbol)
    root = cfg.resolved_path("data")
    df, source = load_intraday(symbol, tf, cfg.data_start,
                               Path(root) / f"{symbol.lower()}_{tf}.csv")
    htf = {}
    for htf_tf in HTF_MAP.get(tf, []):
        hdf, _ = load_intraday(symbol, htf_tf, cfg.data_start,
                               Path(root) / f"{symbol.lower()}_{htf_tf}.csv")
        htf[htf_tf] = hdf
    feats, logret = fused_features(df, tf, htf, cfg.feat_window)
    return df, feats, logret, source
