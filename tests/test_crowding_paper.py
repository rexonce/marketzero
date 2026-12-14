import numpy as np
import pandas as pd

from marketzero.equities import EquityUniverse
from scripts.crowding_paper import causal_trailing_quote_volume_mask


def test_crowding_quote_liquidity_mask_is_shifted_and_causal():
    dates = pd.date_range("2024-01-01", periods=9, freq="4h")
    one = np.ones((9, 1))
    universe = EquityUniverse(
        symbols=["X"], dates=dates, open=one, high=one, low=one, close=one,
        volume=one.copy(), close_to_close_ret=np.zeros((9, 1)),
        open_to_open_ret=np.zeros((9, 1)), close_to_open_ret=np.zeros((9, 1)),
        open_to_close_ret=np.zeros((9, 1)), source="test", active=np.ones((9, 1), dtype=bool),
    )
    qv = np.zeros((9, 1))
    qv[-3:, 0] = 1_000_000_000.0
    mask = causal_trailing_quote_volume_mask(
        universe, qv, universe.active,
        bars_per_day=1, lookback_days=4, min_quote_volume=5_000_000.0,
    )
    assert not mask[-2, 0]
    assert mask[-1, 0]


def test_non_4h_intervals_are_rejected():
    import pytest

    from scripts.crowding_paper import validate_supported_interval

    validate_supported_interval("4h")
    with pytest.raises(ValueError, match="validated 4h"):
        validate_supported_interval("1h")
