"""Tests for multi-asset PortfolioEnv: next-open execution, borrow costs, and constraints."""
from __future__ import annotations

import numpy as np
import pytest

from marketzero.equities import compute_equity_features, synthetic_equity_universe
from marketzero.portfolio_env import (
    PortfolioActionSpace,
    PortfolioEnv,
    equal_weight_buy_hold,
    project_weights,
)


def test_project_weights_constraints():
    raw = np.array([0.8, 0.6, -0.5, -0.2])

    # Long-only with per-asset cap and gross cap
    w_lo = project_weights(raw, long_only=True, max_weight=0.4, max_gross_leverage=0.7)
    assert (w_lo >= 0.0).all()
    assert w_lo.max() <= 0.4 + 1e-12
    assert w_lo.sum() == pytest.approx(0.7)

    # Market-neutral: exact zero net exposure, per-asset cap, and gross cap
    w_mn = project_weights(raw, long_only=False, market_neutral=True,
                           max_weight=0.3, max_gross_leverage=1.0)
    assert w_mn.sum() == pytest.approx(0.0, abs=1e-12)
    assert np.abs(w_mn).max() <= 0.3 + 1e-12
    assert np.abs(w_mn).sum() <= 1.0 + 1e-12

    # Unconstrained long/short capped by gross leverage
    w_ls = project_weights(raw, max_weight=0.5, max_gross_leverage=1.0)
    assert np.abs(w_ls).max() <= 0.5 + 1e-12
    assert np.abs(w_ls).sum() == pytest.approx(1.0)


def test_next_open_execution_telescopes_without_lookahead():
    """Holding constant 100% weight in asset 0 under next_open execution must
    telescope exactly to log(open[start + K + 1, 0] / open[start + 1, 0])."""
    u = synthetic_equity_universe(["AAA", "BBB"], n_days=40, seed=4)
    feats = np.zeros((40, 2, 3), dtype=np.float32)
    env = PortfolioEnv(
        feats,
        u.close_to_close_ret,
        u.open_to_open_ret,
        open_to_close_ret=u.open_to_close_ret,
        execution="next_open",
        fee_rate=0.0,
        slippage_rate=0.0,
        short_borrow_rate=0.0,
    )
    start, K = 5, 6
    env.reset(start=start, episode_len=K)
    total_r = 0.0
    for _ in range(K):
        _, r, done, _ = env.step(np.array([1.0, 0.0]))
        total_r += r
    assert done is True
    expected = float(np.log(u.open[start + K + 1, 0] / u.open[start + 1, 0]))
    assert total_r == pytest.approx(expected, abs=1e-10)


def test_turnover_and_short_borrow_cost_accounting():
    T, N, F = 10, 2, 3
    feats = np.zeros((T, N, F), dtype=np.float32)
    c2c = np.zeros((T, N), dtype=np.float64)
    o2o = np.zeros((T, N), dtype=np.float64)
    o2o[3] = [0.02, -0.01]  # accrued when stepping from i=1 in next_open mode

    env = PortfolioEnv(
        feats,
        c2c,
        o2o,
        execution="next_open",
        fee_rate=0.001,
        slippage_rate=0.0005,
        short_borrow_rate=0.0252,  # 0.0001 per trading day at 252 bars/yr
        bars_per_year=252,
        max_gross_leverage=1.0,
    )
    env.reset(start=1, episode_len=3)
    w = np.array([0.5, -0.5])
    _, r, _, info = env.step(w)

    port_simple = 0.5 * np.expm1(0.02) + (-0.5) * np.expm1(-0.01)
    expected_fee = (0.001 + 0.0005) * 1.0           # turnover from [0, 0] -> [0.5, -0.5]
    expected_borrow = (0.0252 / 252) * 0.5          # short notional = 0.5
    expected_r = np.log(1.0 + port_simple) - expected_fee - expected_borrow

    assert info["fee"] == pytest.approx(expected_fee)
    assert info["borrow"] == pytest.approx(expected_borrow)
    assert r == pytest.approx(expected_r)

    # Repeating the same target on the next bar must pay turnover on drifted holdings
    drifted = (w * (1.0 + np.expm1(o2o[3]))) / (1.0 + port_simple)
    assert np.allclose(info["drifted_weights"], drifted)
    _, _, _, info2 = env.step(w)
    expected_drift_turnover = float(np.abs(w - drifted).sum())
    assert expected_drift_turnover > 0.0
    assert info2["turnover"] == pytest.approx(expected_drift_turnover)
    assert info2["fee"] == pytest.approx((0.001 + 0.0005) * expected_drift_turnover)


def test_force_flat_and_windowed_observation():
    u = synthetic_equity_universe(["AAA", "BBB", "CCC"], n_days=25, seed=9)
    feats = np.ones((25, 3, 4), dtype=np.float32)
    env = PortfolioEnv(
        feats, u.close_to_close_ret, u.open_to_open_ret,
        open_to_close_ret=u.open_to_close_ret,
        execution="next_open", obs_window=5,
    )
    obs = env.reset(start=1, episode_len=4)
    assert obs.shape == (5 * 3 * 4 + 3,)
    # Early bars zero-padded
    assert (obs[:3 * 3 * 4] == 0.0).all()

    env.step(np.array([0.4, 0.3, 0.3]))
    env.force_flat()
    _, _, _, info = env.step(np.array([0.4, 0.3, 0.3]))
    assert info["halted"] is True
    assert np.allclose(info["weights"], 0.0)


def test_portfolio_action_space_and_equal_weight_benchmark():
    u = synthetic_equity_universe(["AAA", "BBB", "CCC", "DDD"], n_days=120, seed=2)
    feats, names = compute_equity_features(u, feat_window=3)

    # Market-neutral action space
    aspace = PortfolioActionSpace(
        names, long_only=False, market_neutral=True,
        max_weight=0.35, max_gross_leverage=1.0,
    )
    for a in range(aspace.n_actions):
        w = aspace.action_to_weights(a, feats[80])
        assert w.sum() == pytest.approx(0.0, abs=1e-12)
        assert np.abs(w).max() <= 0.35 + 1e-12
        assert np.abs(w).sum() <= 1.0 + 1e-12

    # Low-vol tilt assigns strictly higher weight to lower z-scored vol
    bar = np.zeros((4, len(names)), dtype=np.float32)
    bar[:, names.index("vol20")] = [-2.0, -0.5, 0.5, 2.0]
    aspace_lo = PortfolioActionSpace(names, long_only=True, max_weight=1.0)
    w_vol = aspace_lo.action_to_weights(4, bar)
    assert w_vol[0] > w_vol[1] > w_vol[2] > w_vol[3] > 0.0

    # Equal-weight buy-and-hold matches zero-fee constant equal-weight PortfolioEnv
    start, K = 50, 20
    bh = equal_weight_buy_hold(u, start, start + K, execution="next_open")
    env = PortfolioEnv(
        feats, u.close_to_close_ret, u.open_to_open_ret,
        open_to_close_ret=u.open_to_close_ret,
        execution="next_open", fee_rate=0.0, slippage_rate=0.0,
        short_borrow_rate=0.0, long_only=True,
    )
    env.reset(start=start, episode_len=K)
    eq_w = np.full(4, 0.25)
    env_rets = [env.step(eq_w)[1] for _ in range(K)]
    assert np.allclose(env_rets, bh)
