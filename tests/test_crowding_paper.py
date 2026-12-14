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


def test_okx_bar_and_bars_per_day_follow_config_interval():
    from scripts.crowding_paper import bars_per_day_for_interval, okx_bar_for_interval

    assert okx_bar_for_interval("4h") == "4H"
    assert bars_per_day_for_interval("4h") == 6
    assert okx_bar_for_interval("1h") == "1H"
    assert bars_per_day_for_interval("1h") == 24
