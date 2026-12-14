"""Tests for Level-2 Meta-Portfolio Stochastic MuZero Environment."""
from __future__ import annotations

import numpy as np
import pytest

from marketzero.actor import play_episode
from marketzero.alpha_search import AlphaExpr, AlphaMetrics, AlphaPool, DiscoveredAlpha
from marketzero.buffer import ReplayBuffer
from marketzero.config import Config
from marketzero.equities import EquityUniverse, synthetic_equity_universe
from marketzero.meta_portfolio import (
    MetaPortfolioEnv,
    build_action_book,
    compute_meta_features,
)
from marketzero.models import MuZeroNet
from marketzero.portfolio_env import PortfolioEnv
from marketzero.trainer import MuZeroTrainer


def _dummy_pool() -> AlphaPool:
    m = AlphaMetrics(0.02, 0.5, 0.8, 0.1, 0.5, 0.1, 100)
    f1 = DiscoveredAlpha(
        expr=AlphaExpr("ts_ema", (AlphaExpr("parkinson_vol"),), window=20),
        sign=-1, weight=0.6, train_score=1.0, train_metrics=m, val_metrics=m,
    )
    f2 = DiscoveredAlpha(
        expr=AlphaExpr("ts_mean", (AlphaExpr("idio_ret5"),), window=10),
        sign=-1, weight=0.4, train_score=0.8, train_metrics=m, val_metrics=m,
    )
    return AlphaPool(factors=[f1, f2])


def test_action_book_and_meta_features_are_strictly_causal():
    """Scrambling all universe bars strictly after t0 must NOT alter book weights or meta features <= t0."""
    u1 = synthetic_equity_universe(["A", "B", "C", "D", "E", "F"], n_days=180, seed=19)
    t0 = 110
    rng = np.random.default_rng(77)

    op2, hi2, lo2, cl2, vo2 = (
        u1.open.copy(), u1.high.copy(), u1.low.copy(), u1.close.copy(), u1.volume.copy()
    )
    c2c2 = u1.close_to_close_ret.copy()
    o2o2 = u1.open_to_open_ret.copy()
    c2o2 = u1.close_to_open_ret.copy()
    o2c2 = u1.open_to_close_ret.copy()

    sc = rng.uniform(0.4, 2.8, size=cl2[t0 + 1:].shape)
    op2[t0 + 1:] *= sc
    hi2[t0 + 1:] *= sc
    lo2[t0 + 1:] *= sc
    cl2[t0 + 1:] *= sc
    vo2[t0 + 1:] *= rng.uniform(0.1, 6.0, size=vo2[t0 + 1:].shape)
    c2c2[t0 + 1:] = rng.normal(0.0, 0.06, size=c2c2[t0 + 1:].shape)
    o2o2[t0 + 1:] = rng.normal(0.0, 0.06, size=o2o2[t0 + 1:].shape)
    c2o2[t0 + 1:] = rng.normal(0.0, 0.06, size=c2o2[t0 + 1:].shape)
    o2c2[t0 + 1:] = rng.normal(0.0, 0.06, size=o2c2[t0 + 1:].shape)

    u2 = EquityUniverse(
        symbols=list(u1.symbols), dates=u1.dates,
        open=op2, high=hi2, low=lo2, close=cl2, volume=vo2,
        close_to_close_ret=c2c2, open_to_open_ret=o2o2,
        close_to_open_ret=c2o2, open_to_close_ret=o2c2,
        source="synthetic",
    )

    pool = _dummy_pool()
    b1 = build_action_book(u1, pool, long_only=False)
    b2 = build_action_book(u2, pool, long_only=False)
    assert np.allclose(b1.weights[:, :t0 + 1, :], b2.weights[:, :t0 + 1, :], atol=1e-12)

    f1, names1 = compute_meta_features(u1, b1, execution="next_open")
    f2, names2 = compute_meta_features(u2, b2, execution="next_open")
    assert names1 == names2
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1[:t0 + 1], f2[:t0 + 1], atol=1e-12)


def test_meta_env_matches_portfolio_env_and_counterfactual_rewards_exact():
    """MetaPortfolioEnv accounting must match PortfolioEnv identically and cf_rewards[a] == reward."""
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=160, seed=5)
    pool = _dummy_pool()
    book = build_action_book(u, pool, long_only=False, max_weight=0.35, max_gross_leverage=1.0)
    feats, _ = compute_meta_features(u, book, execution="next_open")

    meta_env = MetaPortfolioEnv(
        feats, u, book,
        execution="next_open", fee_rate=0.0003, slippage_rate=0.0005,
        short_borrow_rate=0.015, bars_per_year=252, obs_window=10,
    )
    ref_env = PortfolioEnv(
        np.zeros((u.n_bars, u.n_assets, 1), dtype=np.float32),
        u.close_to_close_ret, open_to_open_ret=u.open_to_open_ret,
        open_to_close_ret=u.open_to_close_ret,
        dates=u.dates, symbols=u.symbols,
        execution="next_open", fee_rate=0.0003, slippage_rate=0.0005,
        short_borrow_rate=0.015, bars_per_year=252,
        long_only=False, market_neutral=False, max_weight=0.35, max_gross_leverage=1.0,
    )

    meta_env.reset(start=40, episode_len=25)
    ref_env.reset(start=40, episode_len=25)
    actions = [3, 7, 1, 0, 6, 8, 2, 4, 5, 3]
    for idx, act in enumerate(actions):
        t_cur = 40 + idx
        scale = 0.8
        _, r_m, _, info_m = meta_env.step(act, size_scale=scale)
        _, r_p, _, info_p = ref_env.step(book.weights_at(t_cur, act), size_scale=scale)
        assert r_m == pytest.approx(r_p, abs=1e-12)
        assert info_m["cf_rewards"][act] == pytest.approx(r_m, abs=1e-12)
        assert info_m["turnover"] == pytest.approx(info_p["turnover"], abs=1e-12)
        assert info_m["equity"] == pytest.approx(info_p["equity"], abs=1e-12)

    # Verify counterfactual reward matches actual reward when branching to ANY alternative action
    for alt_act in range(book.n_actions):
        e1 = MetaPortfolioEnv(feats, u, book, execution="next_open", obs_window=10)
        e2 = MetaPortfolioEnv(feats, u, book, execution="next_open", obs_window=10)
        e1.reset(start=60, episode_len=5)
        e2.reset(start=60, episode_len=5)
        e1.step(3, size_scale=0.75)
        e2.step(3, size_scale=0.75)
        _, _, _, info_ref = e1.step(0, size_scale=0.75)
        _, r_alt, _, _ = e2.step(alt_act, size_scale=0.75)
        assert info_ref["cf_rewards"][alt_act] == pytest.approx(r_alt, abs=1e-12)


def test_stochastic_muzero_trains_end_to_end_on_meta_portfolio_env():
    """Stochastic MuZero (chance_codes=4) + consistency + multi-asset counterfactual augmentation."""
    u = synthetic_equity_universe(["A", "B", "C", "D", "E", "F"], n_days=220, seed=13)
    pool = _dummy_pool()
    book = build_action_book(u, pool, long_only=False)
    feats, _ = compute_meta_features(u, book, execution="next_open")

    env = MetaPortfolioEnv(
        feats, u, book, execution="next_open", obs_window=12, burn_in=25,
    )
    cfg = Config()
    cfg.obs_window = 12
    cfg.env_n_actions = book.n_actions
    cfg.env_episode_len = 30
    cfg.model_hidden = 48
    cfg.model_latent = 32
    cfg.model_chance_codes = 4
    cfg.mcts_sims = 6
    cfg.mcts_leaf_batch = 3
    cfg.train_batch_size = 16
    cfg.train_unroll = 3
    cfg.train_reward_scale = 40.0
    cfg.train_consistency_w = 0.5
    cfg.train_action_augment = 0.5
    cfg.train_chance_commitment_w = 0.25
    cfg.train_scalar_transform = True
    cfg.data_bars_per_year = 252

    net = MuZeroNet(
        obs_dim=env.n_features, n_actions=env.n_actions,
        hidden=cfg.model_hidden, latent=cfg.model_latent,
        support=cfg.model_support, window=cfg.obs_window,
        n_feat=env.n_bar_feat, tx_layers=1,
        reward_scale=cfg.train_reward_scale,
        chance_codes=cfg.model_chance_codes,
        scalar_transform_enabled=True,
    )
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity=8, seed=0)
    for _ in range(2):
        g = play_episode(env, net, cfg, rng, training=True, episode_len=28)
        assert len(g.cf_rewards) == len(g)
        buf.append(g, 1.0)

    trainer = MuZeroTrainer(net, cfg)
    losses = trainer.train_epochs(buf, 2)
    for k in ("policy", "value", "reward", "consistency", "afterstate_value", "chance",
              "chance_commitment", "augment", "total"):
        assert k in losses and np.isfinite(losses[k]), f"bad loss {k}: {losses}"


def test_meta_observation_contains_drifted_holdings_and_chance_excludes_account_block():
    """The meta state must be Markov: actual drifted holdings are observable,
    while the stochastic chance encoder must not read stance/holdings."""
    import torch
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=120, seed=23)
    pool = _dummy_pool()
    book = build_action_book(u, pool, long_only=False)
    feats, _ = compute_meta_features(u, book, execution="next_open")
    env = MetaPortfolioEnv(feats, u, book, execution="next_open", obs_window=8)
    obs0 = env.reset(start=30, episode_len=8)
    assert obs0.shape == (8 * env.n_bar_feat + 1 + u.n_assets,)
    np.testing.assert_allclose(obs0[-u.n_assets:], 0.0, atol=1e-8)

    obs1, _, _, _ = env.step(book.n_actions - 1, size_scale=1.0)  # MARKET_BETA
    np.testing.assert_allclose(obs1[-u.n_assets:], env.w, atol=1e-8)
    assert np.abs(obs1[-u.n_assets:]).sum() > 0.0

    net = MuZeroNet(
        obs_dim=env.n_features, n_actions=env.n_actions, hidden=24, latent=12,
        support=5, window=8, n_feat=env.n_bar_feat, tx_layers=1, chance_codes=4,
    )
    x = torch.as_tensor(obs1, dtype=torch.float32).unsqueeze(0).repeat(2, 1)
    x2 = x.clone()
    x2[1, -(u.n_assets + 1):] += 0.37  # alter only stance+holdings account block
    assert torch.allclose(net.encode_chance(x)[2], net.encode_chance(x2)[2])


def test_next_open_risk_mu_is_close_causal_not_future_overnight():
    u = synthetic_equity_universe(["A", "B", "C"], n_days=100, seed=31)
    pool = _dummy_pool()
    book = build_action_book(u, pool, long_only=False)
    feats, _ = compute_meta_features(u, book, execution="next_open")
    env = MetaPortfolioEnv(feats, u, book, execution="next_open", obs_window=4)
    env.reset(start=40, episode_len=5)
    _, _, _, info = env.step(book.n_actions - 1)
    expected = float(u.close_to_close_ret[41].mean())
    assert info["mu"] == pytest.approx(expected, abs=1e-12)
