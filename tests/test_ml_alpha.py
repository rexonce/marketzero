import numpy as np
import pytest

from marketzero.alpha_search import TERMINALS
from marketzero.equities import synthetic_equity_universe
from marketzero.ml_alpha import (
    active_age,
    build_ml_alpha_features,
    collect_ml_rows,
    forward_residual_returns,
    hysteresis_quantile_weights,
    masked_signal_weights,
)


def test_ml_alpha_features_and_labels_respect_active_mask():
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=80, seed=5)
    active = np.ones_like(u.close, dtype=bool)
    active[:20, 0] = False
    active[50:, 1] = False
    u.active = active
    feats, ages = build_ml_alpha_features(u)
    labels, valid = forward_residual_returns(u)
    assert feats.shape[:2] == u.close.shape
    assert feats.shape[2] > 10
    assert np.isnan(feats[10, 0, :len(TERMINALS)]).all()
    assert ages[19, 0] == 0
    assert ages[20, 0] == 1
    assert not valid[10, 0]
    assert not valid[49, 1] or not valid[50, 1]


def test_ml_row_collection_requires_warmup_and_masked_weights_exclude_inactive():
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=60, seed=6)
    active = np.ones_like(u.close, dtype=bool)
    active[:15, 0] = False
    active[30, 0] = False
    u.active = active
    feats, ages = build_ml_alpha_features(u)
    labels, valid = forward_residual_returns(u)
    X, y = collect_ml_rows(feats, labels, valid, ages, 0, 55, warmup_bars=20)
    assert len(X) == len(y)
    assert len(X) > 0
    signal = np.full_like(u.close, np.nan, dtype=np.float64)
    signal[30] = np.array([10.0, 1.0, 0.0, -1.0, -2.0])
    w = masked_signal_weights(signal, active, max_weight=1.0, max_gross=1.0)
    assert w[30, 0] == 0.0
    assert np.isclose(np.abs(w[30]).sum(), 1.0)
    assert np.isfinite(w[30]).all()


def test_masked_signal_caps_preserve_long_short_balance():
    active = np.ones((1, 5), dtype=bool)
    signal = np.array([[np.nan, -2.0, -1.0, 1.0, 2.0]])
    active[0, 0] = False
    w = masked_signal_weights(signal, active, max_weight=0.2, max_gross=1.0)[0]
    long_gross = w[w > 0].sum()
    short_gross = -w[w < 0].sum()
    assert np.isclose(long_gross, short_gross)
    assert abs(w.sum()) < 1e-10
    assert np.max(np.abs(w)) <= 0.2 + 1e-12
    assert w[0] == 0.0


def test_cap_side_balanced_equalizes_feasible_side_gross():
    from marketzero.ml_alpha import _cap_side_balanced

    raw = np.array([0.25, 0.25, -0.1, -0.1, -0.1, -0.1, -0.1])
    out = _cap_side_balanced(raw, max_weight=0.2)
    long_gross = out[out > 0.0].sum()
    short_gross = -out[out < 0.0].sum()
    assert np.isclose(long_gross, short_gross)
    assert np.isclose(long_gross, 0.4)
    assert abs(out.sum()) < 1e-10


def test_rebalance_every_holds_positions_between_scheduled_rebalances():
    from marketzero.ml_alpha import evaluate_masked_weights

    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=40, seed=8)
    weights = np.zeros((u.n_bars, u.n_assets))
    for t in range(u.n_bars):
        weights[t, t % u.n_assets] = 1.0
    kw = dict(fee_rate=0.0, slippage_rate=0.0, short_borrow_rate=0.0, bars_per_year=252)
    every1 = evaluate_masked_weights(weights, u, 5, 35, rebalance_every=1, **kw)
    every6 = evaluate_masked_weights(weights, u, 5, 35, rebalance_every=6, **kw)
    assert every6["mean_turnover"] < every1["mean_turnover"] * 0.4


def test_quantile_weights_hold_balanced_top_bottom_fractiles():
    active = np.ones((1, 8), dtype=bool)
    signal = np.array([[4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0]])
    w = masked_signal_weights(signal, active, max_weight=1.0, max_gross=1.0, quantile=0.25)[0]
    assert np.count_nonzero(w) == 4
    assert np.isclose(w[w > 0].sum(), 0.5)
    assert np.isclose(w[w < 0].sum(), -0.5)


def test_hysteresis_weights_reduce_noise_churn():
    active = np.ones((30, 10), dtype=bool)
    rng = np.random.default_rng(12)
    base = np.linspace(-1.0, 1.0, 10)
    signal = np.tile(base, (30, 1)) + rng.normal(scale=0.25, size=(30, 10))
    static = masked_signal_weights(signal, active, max_weight=1.0, max_gross=1.0, quantile=0.2)
    smooth = hysteresis_quantile_weights(
        signal, active, entry_quantile=0.2, exit_quantile=0.45,
        max_weight=1.0, max_gross=1.0,
    )
    static_turnover = np.abs(np.diff(static, axis=0)).sum(axis=1).mean()
    smooth_turnover = np.abs(np.diff(smooth, axis=0)).sum(axis=1).mean()
    assert smooth_turnover < static_turnover
    assert np.allclose(np.abs(smooth).sum(axis=1), 1.0, atol=1e-8)


def test_funding_rates_have_correct_long_short_sign():
    from marketzero.ml_alpha import evaluate_masked_weights

    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=40, seed=9)
    u.close_to_close_ret[:] = 0.0
    funding = np.zeros((u.n_bars, u.n_assets))
    funding[10:30, :] = 0.001
    kw = dict(fee_rate=0.0, slippage_rate=0.0, short_borrow_rate=0.0, bars_per_year=252)

    long_w = np.zeros((u.n_bars, u.n_assets)); long_w[:, 0] = 0.5
    _, long_rets = evaluate_masked_weights(
        long_w, u, 5, 35, funding_rates=funding, return_rewards=True, **kw
    )
    assert np.allclose(long_rets[5:24], np.log(1.0 - 0.0005))

    short_w = np.zeros((u.n_bars, u.n_assets)); short_w[:, 0] = -0.5
    _, short_rets = evaluate_masked_weights(
        short_w, u, 5, 35, funding_rates=funding, return_rewards=True, **kw
    )
    assert np.allclose(short_rets[5:24], np.log(1.0 + 0.0005))

    balanced_w = np.zeros((u.n_bars, u.n_assets))
    balanced_w[:, 0] = 0.5; balanced_w[:, 1] = -0.5
    _, balanced_rets = evaluate_masked_weights(
        balanced_w, u, 5, 35, funding_rates=funding, return_rewards=True, **kw
    )
    assert np.allclose(balanced_rets, 0.0)


def test_funding_uses_settlement_time_notional_inside_wealth():
    from marketzero.ml_alpha import evaluate_masked_weights

    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=20, seed=10)
    u.close_to_close_ret[:] = 0.0
    u.close_to_close_ret[11, 0] = np.log(2.0)
    weights = np.zeros((u.n_bars, u.n_assets)); weights[:, 0] = 1.0
    funding = np.zeros((u.n_bars, u.n_assets)); funding[11, 0] = 0.01
    _, rets = evaluate_masked_weights(
        weights, u, 10, 14,
        fee_rate=0.0, slippage_rate=0.0, short_borrow_rate=0.0,
        bars_per_year=252, funding_rates=funding, return_rewards=True,
    )
    assert float(rets[0]) == pytest.approx(np.log(1.98))


def test_funding_features_are_lagged_and_cross_sectional():
    from marketzero.ml_alpha import build_funding_features

    active = np.ones((4, 2), dtype=bool)
    funding = np.zeros((4, 2))
    funding[1, 0] = 0.10
    out = build_funding_features(funding, active)
    assert out.shape == (4, 2, 3)
    assert out[1, 0, 0] == 0.0
    assert np.isfinite(out[2, :, 0]).all()
    # With one positive funded asset and one zero asset, z signs oppose after lag.
    assert out[2, 0, 0] > 0 > out[2, 1, 0]


def test_funding_feature_windows_scale_with_bar_frequency():
    from marketzero.ml_alpha import build_funding_features

    active = np.ones((30, 2), dtype=bool)
    funding = np.zeros((30, 2))
    funding[1, 0] = 0.10
    hourly = build_funding_features(funding, active, bars_per_day=24)
    four_hour = build_funding_features(funding, active, bars_per_day=6)
    # The event drops out of a six-bar 4h "one day" window by t=8 but remains
    # inside the 24-bar hourly one-day window.
    assert hourly[8, 0, 1] > 0.0
    assert four_hour[8, 0, 1] == 0.0


def test_hysteresis_initial_bar_starts_flat():
    rng = np.random.default_rng(4)
    signal = rng.normal(size=(8, 5))
    active = np.ones_like(signal, dtype=bool)
    from marketzero.ml_alpha import hysteresis_quantile_weights
    out = hysteresis_quantile_weights(signal, active, initial_bar=5)
    assert np.all(out[:5] == 0.0)
    assert np.abs(out[5]).sum() > 0.0


def test_evaluate_include_price_false_isolates_funding_cash():
    from marketzero.ml_alpha import evaluate_masked_weights
    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=80, seed=8)
    u.active = np.ones_like(u.close, dtype=bool)
    u.close_to_close_ret[:] = 0.0
    u.close_to_close_ret[11, 0] = np.log(2.0)
    weights = np.zeros_like(u.close)
    weights[:, 0] = 1.0
    funding = np.zeros_like(u.close)
    funding[11, 0] = 0.01
    stats = evaluate_masked_weights(
        weights, u, 10, 50, fee_rate=0.0, slippage_rate=0.0,
        short_borrow_rate=0.0, bars_per_year=365,
        funding_rates=funding, include_price=False,
    )
    # Positive funding is paid by longs on settlement-time notional. A doubled
    # long therefore loses about 2%, not the 1% opening-notional amount.
    assert stats["total_return"] < -0.015


def test_evaluate_return_state_tracks_price_drift():
    from marketzero.ml_alpha import evaluate_masked_weights
    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=80, seed=9)
    u.active = np.ones_like(u.close, dtype=bool)
    u.close_to_close_ret[:] = 0.0
    u.close_to_close_ret[11, 0] = np.log(2.0)
    weights = np.zeros_like(u.close)
    weights[:, 0] = 0.5
    stats, rewards, state_w = evaluate_masked_weights(
        weights, u, 10, 15, fee_rate=0.0, slippage_rate=0.0,
        short_borrow_rate=0.0, bars_per_year=365,
        rebalance_every=10, return_rewards=True, return_state=True,
    )
    assert state_w[0] > 0.59
    assert abs(state_w[1]) < 1e-12


def test_evaluate_missing_weight_rows_do_not_liquidate():
    from marketzero.ml_alpha import evaluate_masked_weights
    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=80, seed=10)
    u.active = np.ones_like(u.close, dtype=bool)
    u.close_to_close_ret[:] = 0.0
    weights = np.full_like(u.close, np.nan, dtype=np.float64)
    weights[10, 0] = 0.5
    stats = evaluate_masked_weights(
        weights, u, 10, 15, fee_rate=0.0, slippage_rate=0.0,
        short_borrow_rate=0.0, bars_per_year=365,
        rebalance_every=1,
    )
    # Entering the half-weight position costs one turnover of 0.5 across four
    # bars. If missing rows were treated as zero targets, a second liquidation
    # turnover of 0.5 would double the mean.
    assert stats["mean_turnover"] < 0.13


def test_forward_residual_labels_can_include_long_side_funding_cost():
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=20, seed=7)
    funding = np.zeros_like(u.close, dtype=np.float64)
    funding[1:5, 0] = 0.001
    plain, _ = forward_residual_returns(u, horizon=2)
    adjusted, valid = forward_residual_returns(u, horizon=2, funding_rates=funding)
    assert valid[0, 0]
    assert np.isclose(plain[0, 0] - adjusted[0, 0], 0.0016)
    zero_decision, _ = forward_residual_returns(u, horizon=2, funding_rates=np.zeros_like(funding))
    assert np.allclose(zero_decision[0], plain[0], equal_nan=True)


def test_torch_mlp_alpha_smoke_predicts_finite_rows():
    from marketzero.ml_alpha import fit_torch_mlp_alpha

    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 5)).astype(np.float32)
    y = (0.1 * X[:, 0] - 0.05 * X[:, 1] ** 2).astype(np.float32)
    model = fit_torch_mlp_alpha(X, y, seed=0, max_epochs=2, device="cpu")
    pred = model.predict(X[:11])
    assert pred.shape == (11,)
    assert np.all(np.isfinite(pred))


def test_torch_mlp_alpha_purges_validation_and_excludes_it_from_scalers():
    from marketzero.ml_alpha import fit_torch_mlp_alpha

    rng = np.random.default_rng(1)
    times = np.repeat(np.arange(100), 12)
    X = rng.normal(size=(len(times), 4)).astype(np.float32)
    y = rng.normal(scale=0.01, size=len(times)).astype(np.float32)
    model = fit_torch_mlp_alpha(
        X, y, seed=0, max_epochs=1, device="cpu",
        row_times=times, label_horizon=5,
    )
    assert model.train_end_time + 5 <= model.validation_start_time
    train = times + 5 <= model.validation_start_time
    np.testing.assert_allclose(model.x_mean, X[train].mean(axis=0), rtol=1e-6, atol=1e-7)
    assert not np.allclose(model.x_mean, X.mean(axis=0))


def test_torch_mlp_alpha_adapts_validation_cutoff_for_long_horizons():
    from marketzero.ml_alpha import fit_torch_mlp_alpha

    rng = np.random.default_rng(2)
    times = np.repeat(np.arange(100), 12)
    X = rng.normal(size=(len(times), 3)).astype(np.float32)
    y = rng.normal(scale=0.01, size=len(times)).astype(np.float32)
    model = fit_torch_mlp_alpha(
        X, y, seed=0, max_epochs=1, device="cpu",
        row_times=times, label_horizon=78,
    )
    assert model.validation_start_time > 85
    assert model.train_end_time + 78 <= model.validation_start_time


def test_evaluate_cost_override_replaces_fixed_turnover_cost():
    from marketzero.ml_alpha import evaluate_masked_weights
    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=30, seed=11)
    u.active = np.ones_like(u.close, dtype=bool)
    u.close_to_close_ret[:] = 0.0
    weights = np.zeros_like(u.close)
    weights[10, 0] = 0.5
    kw = dict(
        fee_rate=0.001, slippage_rate=0.0, short_borrow_rate=0.0,
        bars_per_year=365, rebalance_every=1, return_rewards=True,
    )
    _, fixed = evaluate_masked_weights(weights, u, 10, 15, **kw)
    _, overridden = evaluate_masked_weights(
        weights, u, 10, 15, cost_rate_overrides={10: 0.006}, **kw
    )
    assert fixed[0] == pytest.approx(-0.0005)
    assert overridden[0] == pytest.approx(-0.003)
    assert overridden[1:] == pytest.approx(fixed[1:])
