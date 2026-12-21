"""Offline, single-instrument OHLCV hierarchy. Output clock = UTC decision close.

Input index: UTC bar opens (crypto) or exchange session dates (US daily).
No interpolated candles, no dropping missing time steps before generating labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ['open', 'high', 'low', 'close', 'volume']
CRYPTO = {'1m': 1, '5m': 5, '15m': 15, '30m': 30, '1h': 60,
          '4h': 240, '12h': 720, '1d': 1440}
CALENDAR = {'1w': 'W-SUN', '1mo': 'M'}


def _check_prices(bars: pd.DataFrame) -> None:
    if bars.empty:
        raise ValueError('No closed bars by the specified cutoff')
    if (not np.isfinite(bars.to_numpy()).all() or (bars[OHLCV[:4]] <= 0).any().any()
            or (bars.volume < 0).any() or (bars.high < bars[['open', 'close']].max(axis=1)).any()
            or (bars.low > bars[['open', 'close']].min(axis=1)).any()):
        raise ValueError('Invalid OHLCV: expected finite coherent prices and nonnegative volume')


def _session_closes(dates: pd.DatetimeIndex) -> pd.Series:
    # Include full boundary weeks/months so that a truncated file never defines
    # the last session of a period. Handles early closes, DST and holidays.
    import exchange_calendars as xc
    pad = pd.Timedelta(days=40)
    cal = xc.get_calendar('XNYS', start=dates[0] - pad, end=dates[-1] + pad)
    return cal.schedule['close']


def _aggregate(bars: pd.DataFrame, ends: pd.DatetimeIndex, expected) -> pd.DataFrame:
    groups = bars.groupby(ends, sort=True)
    native = groups.agg({'open': 'first', 'high': 'max', 'low': 'min',
                         'close': 'last', 'volume': 'sum'})
    # Keep a missing row at the boundary to invalidate stale context.
    native.loc[groups['close'].count() != expected] = np.nan
    return native


def _features(bars: pd.DataFrame) -> pd.DataFrame:
    # All windows count native bars, NOT forward-filled base steps.
    ret = np.log(bars.close).diff()
    volume = np.log1p(bars.volume)
    return pd.DataFrame({
        'ret': ret,
        'body': np.log(bars.close / bars.open),
        'range': np.log(bars.high / bars.low),
        'momentum4': ret.rolling(4).sum(),
        'risk4': ret.rolling(4).std(),
        'volume_surprise': volume - volume.shift(1).rolling(4).mean(),
    })


def build_hierarchy(raw: pd.DataFrame, market: str, base: str, as_of: str,
                    levels: tuple[str, ...] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Build all compatible resolutions or the requested subset above `base`.

    The series returned alongside features contains the base close, with NaN
    at missing slots. Levels become available exactly on their closing print.
    For intraday crypto the input must be on the declared UTC grid. `as_of`
    is a required observation cutoff, interpreted as UTC if timezone-naive.
    """
    idx = raw.index
    if (not isinstance(idx, pd.DatetimeIndex) or not len(idx) or idx.hasnans
            or not idx.is_unique or not idx.is_monotonic_increasing):
        raise ValueError('Expect a nonempty sorted unique DatetimeIndex')
    cutoff = pd.to_datetime(as_of, utc=True)
    if pd.isna(cutoff):
        raise ValueError('Invalid as_of')
    if market == 'crypto' and base in CRYPTO:
        minutes = CRYPTO[base]
        step = pd.Timedelta(minutes=minutes)
        opens = pd.to_datetime(idx, utc=True)
        if not opens.equals(opens.floor(step)):
            raise ValueError('Crypto opens must match the declared UTC grid')
        observed = opens + step
        allowed = tuple(name for name, n in CRYPTO.items() if n > minutes) + tuple(CALENDAR)
    elif market == 'xnys' and base == '1d':
        if idx.tz is not None or not idx.equals(idx.normalize()):
            raise ValueError('Use naive session dates for XNYS daily bars')
        sessions = _session_closes(idx)
        observed = pd.DatetimeIndex(sessions.reindex(idx))
        if observed.hasnans:
            raise ValueError('Input includes a non-trading XNYS date')
        allowed = tuple(CALENDAR)
    else:
        raise ValueError('Use crypto with a supported base or xnys with 1d')
    levels = allowed if levels is None else levels
    if set(levels) - set(allowed) or len(set(levels)) != len(levels):
        raise ValueError(f'Invalid/duplicate levels; expected a subset of {allowed}')

    closed = observed <= cutoff
    bars = raw.loc[closed, OHLCV].astype(float).copy()
    _check_prices(bars)
    bars.index = observed[closed]
    start, end = bars.index[0], bars.index[-1]
    if market == 'crypto':
        grid = pd.date_range(start, end, freq=step)
    else:
        grid = pd.DatetimeIndex(sessions[(sessions >= start) & (sessions <= end)])
    bars = bars.reindex(grid)
    blocks = [_features(bars).add_prefix(base + '_')]
    for name in levels:
        if market == 'xnys':
            by_period = sessions.groupby(sessions.index.to_period(CALENDAR[name]))
            last = by_period.transform('last')
            ends = pd.DatetimeIndex(last[(sessions >= start) & (sessions <= end)])
            expected = sessions.groupby(last).size().reindex(ends.unique())
        elif name in CALENDAR:
            dates = (grid - step).tz_localize(None).to_period(CALENDAR[name]).unique()
            starts = dates.start_time.tz_localize('UTC')
            boundaries = (dates + 1).start_time.tz_localize('UTC')
            expected = pd.Series((boundaries - starts) // step, index=boundaries)
            ends = boundaries[boundaries.searchsorted(grid)]
        else:
            ends = grid.ceil(pd.Timedelta(minutes=CRYPTO[name]))
            expected = CRYPTO[name] // minutes
        higher = _aggregate(bars, ends, expected)
        context = _features(higher).reindex(grid, method='ffill')
        blocks.append(context.add_prefix(name + '_'))
    features = pd.concat(blocks, axis=1)
    features.index.name = 'decision_utc'
    return features, bars.close


def direction(close: pd.Series, horizon: int) -> pd.Series:
    """Strictly positive close-to-close move, ties are non-up. Reject gap crossings."""
    if horizon < 1:
        raise ValueError('Expected horizon >= 1')
    valid = close.rolling(horizon + 1).count().shift(-horizon) == horizon + 1
    return (close.shift(-horizon) > close).astype(float).where(valid)
