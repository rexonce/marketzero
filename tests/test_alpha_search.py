"""Tests for Phase 3 Automated Novel Alpha Discovery Engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketzero.alpha_search import (
    BINARY_OPS,
    BINARY_ROLLING_OPS,
    ROLLING_OPS,
    TERMINALS,
    UNARY_OPS,
    AlphaExpr,
    AlphaPool,
    AlphaSearchEngine,
    SearchConfig,
    augment_equity_features,
    evaluate_alpha,
    extract_base_panels,
    forward_returns,
    panel_correlation,
)
from marketzero.equities import (
    EquityUniverse,
    PanelFeatureScaler,
    synthetic_equity_universe,
)
from marketzero.portfolio_env import PortfolioEnv


def test_all_grammar_operators_are_strictly_causal():
    """Mutating future bars t > t0 must NEVER alter any terminal or operator at <= t0."""
    u1 = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=140, seed=11)
    t0 = 90

    # Clone universe and scramble all bars strictly after t0
    rng = np.random.default_rng(99)
    op2 = u1.open.copy()
    hi2 = u1.high.copy()
    lo2 = u1.low.copy()
    cl2 = u1.close.copy()
    vo2 = u1.volume.copy()
    c2c2 = u1.close_to_close_ret.copy()
    o2o2 = u1.open_to_open_ret.copy()
    c2o2 = u1.close_to_open_ret.copy()
    o2c2 = u1.open_to_close_ret.copy()

    scale = rng.uniform(0.5, 2.5, size=cl2[t0 + 1:].shape)
    op2[t0 + 1:] *= scale
    hi2[t0 + 1:] *= scale
    lo2[t0 + 1:] *= scale
    cl2[t0 + 1:] *= scale
    vo2[t0 + 1:] *= rng.uniform(0.2, 5.0, size=vo2[t0 + 1:].shape)
    c2c2[t0 + 1:] = rng.normal(0.0, 0.05, size=c2c2[t0 + 1:].shape)
    o2o2[t0 + 1:] = rng.normal(0.0, 0.05, size=o2o2[t0 + 1:].shape)
    c2o2[t0 + 1:] = rng.normal(0.0, 0.05, size=c2o2[t0 + 1:].shape)
    o2c2[t0 + 1:] = rng.normal(0.0, 0.05, size=o2c2[t0 + 1:].shape)

    u2 = EquityUniverse(
        symbols=list(u1.symbols),
        dates=u1.dates,
        open=op2, high=hi2, low=lo2, close=cl2, volume=vo2,
        close_to_close_ret=c2c2, open_to_open_ret=o2o2,
        close_to_open_ret=c2o2, open_to_close_ret=o2c2,
        source="synthetic",
    )

    p1 = extract_base_panels(u1)
    p2 = extract_base_panels(u2)
    for term in TERMINALS:
        assert np.allclose(p1[term][:t0 + 1], p2[term][:t0 + 1], atol=1e-12), f"terminal {term} leaked"

    a = AlphaExpr("ret1")
    b = AlphaExpr("gap")
    exprs: list[AlphaExpr] = []
    exprs.extend(AlphaExpr(op, (a,)) for op in UNARY_OPS)
    exprs.extend(AlphaExpr(op, (a,), window=10) for op in ROLLING_OPS)
    exprs.extend(AlphaExpr(op, (a, b)) for op in BINARY_OPS)
    exprs.extend(AlphaExpr(op, (a, b), window=10) for op in BINARY_ROLLING_OPS)

    for e in exprs:
        v1 = e.evaluate(p1)
        v2 = e.evaluate(p2)
        assert np.all(np.isfinite(v1))
        assert np.allclose(v1[:t0 + 1], v2[:t0 + 1], atol=1e-12), f"op {e.to_formula()} leaked future data"

    # Verify ts_corr matches exact window-centered Pearson correlation
    x = np.arange(20, dtype=np.float64)[:, None] * np.array([[1.0, -2.0]])
    y = np.sin(x) + 0.3 * x
    corr = AlphaExpr("ts_corr", (AlphaExpr("x"), AlphaExpr("y")), window=6).evaluate({"x": x, "y": y})
    for t in range(5, 20):
        for k in range(2):
            expected = np.corrcoef(x[t - 5:t + 1, k], y[t - 5:t + 1, k])[0, 1]
            assert corr[t, k] == pytest.approx(expected, abs=1e-6)


def test_forward_returns_alignment_matches_portfolio_env():
    u = synthetic_equity_universe(["A", "B", "C"], n_days=40, seed=3)
    fwd_no, end_no = forward_returns(u, execution="next_open")
    assert end_no == u.n_bars - 2
    assert np.allclose(fwd_no[:end_no], u.open_to_open_ret[2:])

    fwd_cl, end_cl = forward_returns(u, execution="close")
    assert end_cl == u.n_bars - 1
    assert np.allclose(fwd_cl[:end_cl], u.close_to_close_ret[1:])


def test_alpha_search_recovers_planted_cross_sectional_alpha():
    """Plant a genuine cross-sectional alpha into synthetic next-open returns and verify discovery."""
    rng = np.random.default_rng(123)
    T, N = 420, 8
    dates = pd.date_range("2020-01-02", periods=T, freq="B", name="date")

    # Generate overnight gaps and build next-open returns with a strong planted
    # cross-sectional reversal to 5-day average gap (strictly causal at t -> t+2 open-to-open).
    gaps = rng.normal(0.0, 0.012, size=(T, N))
    gap_ma5 = pd.DataFrame(gaps).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float64)
    gap_ma5_cs = gap_ma5 - gap_ma5.mean(axis=1, keepdims=True)

    o2o = rng.normal(0.0, 0.008, size=(T, N))
    o2o[2:] += -0.45 * gap_ma5_cs[:-2]

    open_px = 100.0 * np.exp(np.cumsum(o2o, axis=0))
    intraday = rng.normal(0.0, 0.006, size=(T, N))
    close_px = open_px * np.exp(intraday)
    high_px = np.maximum(open_px, close_px) * 1.005
    low_px = np.minimum(open_px, close_px) * 0.995
    vol = rng.integers(1_000_000, 10_000_000, size=(T, N)).astype(np.float64)
    c2c = np.zeros((T, N), dtype=np.float64)
    c2c[1:] = np.log(close_px[1:] / close_px[:-1])

    u = EquityUniverse(
        symbols=[f"S{i}" for i in range(N)],
        dates=dates,
        open=open_px, high=high_px, low=low_px, close=close_px, volume=vol,
        close_to_close_ret=c2c, open_to_open_ret=o2o,
        close_to_open_ret=gaps, open_to_close_ret=intraday,
        source="synthetic",
    )

    scfg = SearchConfig(
        population_size=24,
        generations=6,
        pool_size=4,
        max_corr=0.60,
        seed=7,
        execution="next_open",
        warmup_bars=25,
        train_frac=0.65,
        purge_bars=5,
        fee_rate=0.0002,
        slippage_rate=0.0002,
    )
    pool = AlphaSearchEngine(scfg).run(u)
    assert len(pool) >= 1
    assert pool.val_metrics is not None
    # Strictly out-of-sample composite pool must strongly recover the planted alpha
    assert pool.val_metrics.ic_mean > 0.15
    assert pool.val_metrics.net_sharpe > 1.5

    # Pairwise correlation inside the pool on the training slice must obey max_corr
    panels = extract_base_panels(u)
    tr_s, tr_e = pool.metadata["train_range"]
    sigs = [f.evaluate(panels) for f in pool.factors]
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            assert abs(panel_correlation(sigs[i], sigs[j], tr_s, tr_e)) <= scfg.max_corr + 1e-6


def test_alpha_pool_json_roundtrip_and_portfolio_env_integration(tmp_path):
    u = synthetic_equity_universe(["AAPL", "MSFT", "GOOGL", "AMZN", "META"], n_days=260, seed=5)
    scfg = SearchConfig(
        population_size=16,
        generations=3,
        pool_size=3,
        max_corr=0.60,
        seed=5,
        warmup_bars=25,
        train_frac=0.65,
        purge_bars=5,
    )
    pool1 = AlphaSearchEngine(scfg).run(u)
    pool2 = AlphaSearchEngine(scfg).run(u)
    assert [f.formula for f in pool1.factors] == [f.formula for f in pool2.factors]

    path = pool1.save_json(tmp_path / "pool.json")
    loaded = AlphaPool.load_json(path)
    assert [f.formula for f in loaded.factors] == [f.formula for f in pool1.factors]

    t1, names1 = pool1.transform(u)
    t2, names2 = loaded.transform(u)
    assert names1 == names2
    assert np.allclose(t1, t2)

    # Plug augmented features straight into PanelFeatureScaler + PortfolioEnv
    feats, all_names = augment_equity_features(u, loaded, feat_window=5)
    assert feats.shape == (u.n_bars, u.n_assets, len(all_names))
    tr_end = loaded.metadata["train_range"][1]
    scaler = PanelFeatureScaler().fit(feats[:tr_end])
    env = PortfolioEnv(
        scaler.transform(feats),
        u.close_to_close_ret,
        open_to_open_ret=u.open_to_open_ret,
        dates=u.dates,
        symbols=u.symbols,
        execution="next_open",
    )
    obs = env.reset(start=loaded.metadata["val_range"][0], episode_len=15)
    assert obs.shape == (env.n_features,)
    nxt, rew, done, info = env.step(np.full(u.n_assets, 1.0 / u.n_assets))
    assert nxt.shape == obs.shape and np.isfinite(rew) and not done
    assert "turnover" in info

    # Small population_size < len(TERMINALS) must be respected during seeding
    small = AlphaSearchEngine(SearchConfig(
        population_size=4, generations=1, pool_size=3, seed=5, warmup_bars=25
    )).run(u)
    assert small.metadata["n_evaluated"] <= 4
