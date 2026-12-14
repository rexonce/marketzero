import numpy as np

from scripts.validate_funding_carry import (
    _trailing_return_z,
    causal_trailing_dollar_volume_mask,
)


class _DummyUniverse:
    def __init__(self, close, volume):
        self.close = close
        self.volume = volume


def test_liquidity_mask_is_shifted_and_causal():
    close = np.ones((6, 1))
    volume = np.array([[10.0], [20.0], [30.0], [40.0], [50.0], [60.0]])
    active = np.ones_like(close, dtype=bool)
    out = causal_trailing_dollar_volume_mask(
        _DummyUniverse(close, volume), active,
        bars_per_day=1, lookback_days=3, min_dollar_volume=21.0,
    )
    # At bar 3 the causal median is over bars 0..2 (20), so the asset is not
    # eligible even though including the just-closed bar 3 would pass.
    assert not out[3, 0]
    # At bar 4 the causal median is over bars 1..3 (30), so it becomes eligible.
    assert out[4, 0]


def test_liquidity_mask_preserves_inactive_assets():
    close = np.ones((6, 2))
    volume = np.full((6, 2), 100.0)
    active = np.ones_like(close, dtype=bool)
    active[:, 1] = False
    out = causal_trailing_dollar_volume_mask(
        _DummyUniverse(close, volume), active,
        bars_per_day=1, lookback_days=3, min_dollar_volume=10.0,
    )
    assert not out[:, 1].any()
    assert out[-1, 0]


def test_liquidity_mask_does_not_reset_trailing_return_warmup():
    rng = np.random.default_rng(3)
    u = _DummyUniverse(np.ones((30, 4)), np.ones((30, 4)))
    u.close_to_close_ret = rng.normal(scale=0.01, size=(30, 4))
    tradable = np.ones((30, 4), dtype=bool)
    liquid = tradable.copy()
    liquid[10:26, 0] = False
    out = _trailing_return_z(u, tradable, 3, z_mask=liquid)
    assert np.isfinite(out[26, 0])
    assert np.isnan(out[25, 0])
