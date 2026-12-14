"""Multi-asset crypto data pipeline: Binance USDT-perp/spot klines aligned into
the same asset-class-agnostic `EquityUniverse` panel used by the equity engine.

Why crypto cross-sectional 4h/1h is statistically attractive:
  - 24/7 continuous trading -> perfectly regular bar calendar, no overnight gaps
    (close[t] == open[t+1]), so close execution is honest and standard.
  - ~6x more bars per year at 4h (2190 vs 365 daily) -> stronger statistics.
  - Cross-sectional dispersion across coins is several times larger than across
    mega-cap U.S. equities -> wider breadth for cross-sectional selection.

Survivorship-bias warning: a static list of currently liquid Binance pairs omits
delisted/collapsed historical constituents (LUNA, FTT, ...). Research-prototype
results carry this bias until evaluated on a point-in-time listing dataset.

Execution semantics: crypto markets are continuous, so "close" execution means
orders decided at close[t] fill at (approximately) the same price as open[t+1]
and earn close-to-close return[t+1] -- already modeled exactly by PortfolioEnv
and forward_returns.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .equities import EquityUniverse
from .intraday import TF_MINUTES, load_intraday

DEFAULT_CRYPTO_UNIVERSE: list[str] = [
    # Liquid USDT pairs with multi-year Binance history (listing-aware selection)
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "SOLUSDT", "DOGEUSDT", "TRXUSDT", "LINKUSDT", "LTCUSDT",
    "ATOMUSDT", "ETCUSDT", "XLMUSDT", "NEOUSDT", "EOSUSDT",
    "AVAXUSDT", "MATICUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT",
]

CRYPTO_SURVIVORSHIP_WARNING = (
    "Static crypto ticker list in use: results carry survivorship bias "
    "(delisted/collapsed coins like LUNA/FTT are absent) until evaluated on a "
    "point-in-time Binance listing dataset."
)


def _cache_name(symbol: str, interval: str) -> str:
    return f"{symbol.lower()}_{interval}.csv"


def load_crypto_universe(
    symbols: list[str],
    interval: str = "4h",
    start: str = "2020-01-01",
    cache_dir: Path | str = "data/crypto",
    use_proxy: bool = True,
    min_history_frac: float = 0.85,
    progress: bool = False,
    warn_survivorship: bool = True,
    cache_only: bool = False,
) -> EquityUniverse:
    """Fetch & align a multi-coin Binance kline panel into an EquityUniverse.

    Each symbol is incrementally cached as its own CSV. Symbols whose history
    covers less than `min_history_frac` of the longest series are dropped
    (young listings), and the rest are aligned to their common bar calendar.
    """
    if interval not in TF_MINUTES:
        raise ValueError(f"unsupported interval: {interval}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    dropped: list[str] = []
    for sym in symbols:
        try:
            df, src = load_intraday(
                sym, interval, start, cache_dir / _cache_name(sym, interval),
                use_proxy=use_proxy, progress=progress, cache_only=cache_only,
            )
            frames[sym] = df[["open", "high", "low", "close", "volume"]]
            if progress:
                print(f"  {sym}: {len(df)} bars [{df.index[0].date()} .. {df.index[-1].date()}] ({src})")
        except Exception as exc:  # noqa: BLE001 - skip illiquid/unlisted pairs
            dropped.append(f"{sym} ({exc})")
    if len(frames) < 2:
        raise ValueError(f"fewer than 2 crypto symbols loaded; failures: {dropped}")

    # Drop young listings: require coverage of most of the longest history
    max_len = max(len(df) for df in frames.values())
    keep = [s for s, df in frames.items() if len(df) >= min_history_frac * max_len]
    for s in list(frames):
        if s not in keep:
            dropped.append(f"{s} (young listing: {len(frames[s])}/{max_len} bars)")
            del frames[s]

    # Drop delisted/migrated pairs: a symbol whose series ENDS far before the
    # global latest bar (e.g. MATIC->POL migration) would otherwise truncate the
    # entire aligned panel at its death date. Rectangular panels cannot carry
    # dead coins; the survivorship warning documents this honest limitation.
    if frames:
        max_end = max(df.index[-1] for df in frames.values())
        end_tol = pd.Timedelta(minutes=TF_MINUTES[interval] * 8)
        for s in list(frames):
            if frames[s].index[-1] < max_end - end_tol:
                dropped.append(f"{s} (delisted/migrated: last bar {frames[s].index[-1].date()})")
                del frames[s]
    if len(frames) < 2:
        raise ValueError(f"fewer than 2 crypto symbols survive history filter; dropped: {dropped}")

    # Common bar calendar: crypto trades 24/7 so intersection is near-complete;
    # a few missing bars per symbol are tolerated by forward-fill of prices ONLY
    # across gaps of <= 2 bars, beyond which the symbol would have been dropped.
    common_idx: pd.DatetimeIndex | None = None
    for sym, df in frames.items():
        idx = pd.DatetimeIndex(df.index).sort_values().unique()
        common_idx = idx if common_idx is None else common_idx.intersection(idx)
    if common_idx is None or len(common_idx) < 50:
        raise ValueError(f"insufficient overlapping bars across crypto symbols ({common_idx is None or len(common_idx)})")
    common_idx = common_idx.sort_values()

    kept_syms = list(frames.keys())
    T, N = len(common_idx), len(kept_syms)
    op = np.empty((T, N), dtype=np.float64)
    hi = np.empty((T, N), dtype=np.float64)
    lo = np.empty((T, N), dtype=np.float64)
    cl = np.empty((T, N), dtype=np.float64)
    vo = np.empty((T, N), dtype=np.float64)
    for k, sym in enumerate(kept_syms):
        sub = frames[sym].reindex(common_idx)
        # forward-fill at most 2 consecutive missing bars (rare exchange hiccups);
        # longer outages would have failed the history filter anyway
        sub = sub.ffill(limit=2)
        if sub[["open", "close"]].isna().any().any():
            bad = int(sub["close"].isna().sum())
            raise ValueError(f"{sym}: {bad} unfillable missing bars inside common calendar")
        op[:, k] = sub["open"].to_numpy(dtype=np.float64)
        hi[:, k] = sub["high"].to_numpy(dtype=np.float64)
        lo[:, k] = sub["low"].to_numpy(dtype=np.float64)
        cl[:, k] = sub["close"].to_numpy(dtype=np.float64)
        vo[:, k] = np.nan_to_num(sub["volume"].to_numpy(dtype=np.float64), nan=0.0)

    c2c = np.zeros((T, N), dtype=np.float64)
    o2o = np.zeros((T, N), dtype=np.float64)
    c2o = np.zeros((T, N), dtype=np.float64)
    o2c = np.log(np.maximum(cl, 1e-12) / np.maximum(op, 1e-12))
    c2c[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))
    o2o[1:] = np.log(np.maximum(op[1:], 1e-12) / np.maximum(op[:-1], 1e-12))
    c2o[1:] = np.log(np.maximum(op[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))

    if warn_survivorship:
        warnings.warn(CRYPTO_SURVIVORSHIP_WARNING, UserWarning, stacklevel=2)

    return EquityUniverse(
        symbols=kept_syms,
        dates=common_idx,
        open=op, high=hi, low=lo, close=cl, volume=vo,
        close_to_close_ret=c2c,
        open_to_open_ret=o2o,
        close_to_open_ret=c2o,
        open_to_close_ret=o2c,
        source=f"binance-{interval}",
        survivorship_warning=CRYPTO_SURVIVORSHIP_WARNING,
    )
