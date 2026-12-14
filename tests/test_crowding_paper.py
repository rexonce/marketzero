import numpy as np
import pytest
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


def test_decision_cost_override_uses_impact_with_slippage_floor():
    import pandas as pd
    from types import SimpleNamespace

    from scripts.funding_carry_paper import decision_cost_rate_overrides

    cfg = SimpleNamespace(env_fee_rate=0.001, env_slippage_rate=0.0005)
    universe = SimpleNamespace(dates=pd.DatetimeIndex(["2026-01-01 00:00:00"]))
    rec = {
        "date": "2026-01-01 00:00:00",
        "execution_estimate": {"turnover": 1.0, "impact_bps_ex_fees": 9.8, "complete": True},
    }
    assert decision_cost_rate_overrides(cfg, [rec], universe)[0] == pytest.approx(0.00198)
    rec["execution_estimate"]["impact_bps_ex_fees"] = 1.0
    assert decision_cost_rate_overrides(cfg, [rec], universe)[0] == pytest.approx(0.0015)
    rec["execution_estimate"]["impact_bps_ex_fees"] = None
    assert decision_cost_rate_overrides(cfg, [rec], universe) == {}
    rec["execution_estimate"] = {
        "turnover": 1.0,
        "complete": False,
        "assets": [{
            "target_notional": 20000.0,
            "filled_notional": 10000.0,
            "cost_bps": 40.0,
        }],
    }
    # Half the target costs 40bps; the unfilled half is floored at 5bps, so
    # the rate is 10bps fee + 22.5bps measured/floor impact.
    assert decision_cost_rate_overrides(cfg, [rec], universe)[0] == pytest.approx(0.00325)
