"""Point-in-time crypto universe construction.

This module is the foundation layer for removing the static-survivorship bias of
`load_crypto_universe`. It does not drop young, migrated, or dead symbols to
make a rectangular panel. Instead it keeps every requested symbol on a regular
bar calendar, forward-fills prices only for numerical continuity, zeroes volume
outside availability, and records an explicit `(T, N)` active mask.

The mask is necessary infrastructure, not yet a complete trading-model migration:
alpha ranking, portfolio construction, forced liquidation, funding, and borrow
availability must all consume it before point-in-time results can be trusted.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .equities import EquityUniverse
from .intraday import TF_MINUTES, load_intraday

# Includes important dead/migrated large-cap Binance markets omitted by a
# survivor-only static universe. This list is historical research input, not a
# claim that every symbol remains tradable now.
DEFAULT_PIT_CRYPTO_UNIVERSE: list[str] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "SOLUSDT", "DOGEUSDT", "TRXUSDT", "LINKUSDT", "LTCUSDT",
    "ATOMUSDT", "ETCUSDT", "XLMUSDT", "NEOUSDT", "EOSUSDT",
    "AVAXUSDT", "MATICUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT",
    "LUNAUSDT", "FTTUSDT",
]

PIT_CRYPTO_WARNING = (
    "Point-in-time crypto masks reduce listing/delisting survivorship bias but do "
    "not yet model delisting announcement timing, forced liquidation price gaps, "
    "funding, borrow availability, or market depth."
)


def _cache_name(symbol: str, interval: str) -> str:
    return f"{symbol.lower()}_{interval}.csv"


def build_point_in_time_universe_from_frames(
    frames: dict[str, pd.DataFrame],
    interval: str,
    *,
    source: str,
) -> EquityUniverse:
    """Build a regular point-in-time `(T,N)` panel from sparse symbol frames."""
    freq = pd.Timedelta(minutes=TF_MINUTES[interval])
    first = min(df.index[0] for df in frames.values())
    last = max(df.index[-1] for df in frames.values())
    calendar = pd.date_range(first, last, freq=freq)
    T = len(calendar)
    kept = list(frames.keys())
    N = len(kept)
    op = np.empty((T, N), dtype=np.float64)
    hi = np.empty((T, N), dtype=np.float64)
    lo = np.empty((T, N), dtype=np.float64)
    cl = np.empty((T, N), dtype=np.float64)
    vo = np.zeros((T, N), dtype=np.float64)
    active = np.zeros((T, N), dtype=bool)

    for j, sym in enumerate(kept):
        df = frames[sym].reindex(calendar)
        # Archive files can contain flat zero-volume placeholder bars after a
        # contract is effectively dead (notably FTT futures). A zero-volume bar
        # is not executable even if a row exists, so it is conservatively
        # inactive rather than evidence of continued tradability.
        observed = (df["close"].notna() & df["volume"].notna() & (df["volume"] > 0.0)).to_numpy()
        active[observed, j] = True
        # Do not bridge even isolated missing bars: at bar t a live policy cannot
        # yet know whether a future observation will make the hole look short.
        # Missing bars are therefore conservatively untradable in the causal mask.

        # Interior missing bars are exchange/data outages: fill prices but leave
        # volume at zero. Outside life, use nearest boundary price as a numerical
        # placeholder only; active=False prevents tradability.
        filled = df.ffill().bfill()
        op[:, j] = filled["open"].to_numpy(dtype=np.float64)
        hi[:, j] = filled["high"].to_numpy(dtype=np.float64)
        lo[:, j] = filled["low"].to_numpy(dtype=np.float64)
        cl[:, j] = filled["close"].to_numpy(dtype=np.float64)
        vol = df["volume"].to_numpy(dtype=np.float64)
        vo[:, j] = np.nan_to_num(vol, nan=0.0)
        vo[~active[:, j], j] = 0.0

    c2c = np.zeros((T, N), dtype=np.float64)
    o2o = np.zeros((T, N), dtype=np.float64)
    c2o = np.zeros((T, N), dtype=np.float64)
    o2c = np.log(np.maximum(cl, 1e-12) / np.maximum(op, 1e-12))
    c2c[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))
    o2o[1:] = np.log(np.maximum(op[1:], 1e-12) / np.maximum(op[:-1], 1e-12))
    c2o[1:] = np.log(np.maximum(op[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))
    # No return is economically realized outside the active mask. Zeroing these
    # placeholders prevents artificial flat-price momentum/volatility signals.
    inactive = ~active
    prev_inactive = np.zeros_like(inactive)
    prev_inactive[1:] = inactive[:-1]
    boundary_inactive = inactive | prev_inactive
    # Cross-bar returns spanning inactivity are not tradable continuous returns.
    # In migration/relisting cases they can also compare economically different
    # instruments (notably old/new LUNA), so the first active bar after a hole
    # starts with zero cross-bar return rather than a fictitious jump.
    for arr in (c2c, o2o, c2o):
        arr[boundary_inactive] = 0.0
    o2c[inactive] = 0.0

    warnings.warn(PIT_CRYPTO_WARNING, UserWarning, stacklevel=2)
    return EquityUniverse(
        symbols=kept,
        dates=calendar,
        open=op, high=hi, low=lo, close=cl, volume=vo,
        close_to_close_ret=c2c,
        open_to_open_ret=o2o,
        close_to_open_ret=c2o,
        open_to_close_ret=o2c,
        source=source,
        survivorship_warning=PIT_CRYPTO_WARNING,
        active=active,
    )

def load_point_in_time_crypto_universe(
    symbols: list[str] | None = None,
    interval: str = "4h",
    start: str = "2020-01-01",
    cache_dir: Path | str = "data/crypto",
    use_proxy: bool = True,
    progress: bool = False,
    cache_only: bool = False,
) -> EquityUniverse:
    """Load all requested symbols onto one regular calendar with an active mask.

    `active[t, j]` means symbol `j` was within its observed listed/trading life at
    bar `t`. Prices are finite everywhere solely to keep downstream numerical
    operators well-defined; values outside the active mask are placeholders and
    must never be treated as tradable prices or signals.
    """
    if interval not in TF_MINUTES:
        raise ValueError(f"unsupported interval: {interval}")
    symbols = list(symbols or DEFAULT_PIT_CRYPTO_UNIVERSE)
    cache_dir = Path(cache_dir)
    frames: dict[str, pd.DataFrame] = {}
    failures: list[str] = []
    for sym in symbols:
        try:
            df, src = load_intraday(
                sym, interval, start, cache_dir / _cache_name(sym, interval),
                use_proxy=use_proxy, progress=progress, cache_only=cache_only, allow_sparse=True,
            )
            if len(df) >= 2:
                frames[sym] = df[["open", "high", "low", "close", "volume"]].sort_index()
                if progress:
                    print(f"  {sym}: {len(df)} bars [{df.index[0].date()} .. {df.index[-1].date()}] ({src})")
        except Exception as exc:  # noqa: BLE001 - missing/dead symbols are represented if cached
            failures.append(f"{sym} ({exc})")
    if len(frames) < 2:
        raise ValueError(f"fewer than 2 point-in-time crypto symbols loaded; failures: {failures}")

    return build_point_in_time_universe_from_frames(
        frames, interval, source=f"binance-pit-{interval}"
    )

def build_point_in_time_baseline_book(
    universe: EquityUniverse,
    *,
    max_weight: float = 0.20,
    max_gross_leverage: float = 1.0,
    bars_per_day: int = 6,
):
    """Build the standard 9-stance book with inactive assets masked out.

    There is currently no validated cross-sectional alpha, so alpha stances are
    flat. Economically active stances are cash, +/- market beta, partial beta,
    and inverse-volatility defensive allocation among assets active at that bar.
    """
    from .meta_portfolio import ACTION_NAMES_FULL, PortfolioActionBook
    from .portfolio_env import project_weights

    if universe.active is None:
        raise ValueError("point-in-time baseline book requires universe.active")
    active = universe.active.astype(bool)
    T, N = active.shape
    count = active.sum(axis=1, keepdims=True)
    beta = np.where(count > 0, active / np.maximum(count, 1), 0.0)

    vol_window = max(5, int(round(20 * max(1, bars_per_day))))
    vol = pd.DataFrame(universe.close_to_close_ret).rolling(
        vol_window, min_periods=3
    ).std(ddof=0).to_numpy(dtype=np.float64)
    inv = np.where(active & np.isfinite(vol) & (vol > 1e-4), 1.0 / np.maximum(vol, 1e-4), 0.0)
    inv_sum = inv.sum(axis=1, keepdims=True)
    lowvol = np.where(inv_sum > 1e-12, 0.75 * inv / np.maximum(inv_sum, 1e-12), 0.0)

    empty = np.zeros((T, N), dtype=np.float64)
    raw_actions = [
        empty,                 # CASH
        -0.50 * beta,          # DEFENSIVE_HEDGE
        empty,                 # LS_CONSERVATIVE
        empty,                 # LS_FULL
        lowvol,                # DEFENSIVE_LOWVOL
        empty,                 # LONG_ALPHA_HALF
        empty,                 # LONG_ALPHA_FULL
        0.65 * beta,           # ACTIVE_130_30
        beta,                  # MARKET_BETA
    ]
    projected = []
    for raw in raw_actions:
        out = np.zeros_like(raw)
        for t in range(T):
            out[t] = project_weights(
                raw[t], long_only=False, market_neutral=False,
                max_weight=max_weight, max_gross_leverage=max_gross_leverage,
            )
            out[t] *= active[t]
        projected.append(out)
    return PortfolioActionBook(
        action_names=ACTION_NAMES_FULL,
        weights=np.stack(projected, axis=0),
        long_only=False,
    )
