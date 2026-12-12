import numpy as np
import pytest

from marketzero.config import Config
from marketzero.data import synthetic_daily
from marketzero.environment import TradingEnv, action_to_position, flat_action


def make_env(n=50, fee=0.001, n_actions=3):
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n, 3)).astype(np.float32)
    mu = rng.normal(0.001, 0.02, size=n)
    return TradingEnv(feats, mu, dates=list(range(n)), fee_rate=fee, n_actions=n_actions)


def test_position_mapping():
    assert [action_to_position(a, 3) for a in range(3)] == [-1, 0, 1]
    assert [action_to_position(a, 2) for a in range(2)] == [0, 1]
    assert [action_to_position(a, 5) for a in range(5)] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert flat_action(5) == 2
    assert [action_to_position(a, 5, long_only=True) for a in range(5)] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert [action_to_position(a, 3, long_only=True) for a in range(3)] == [0.0, 0.5, 1.0]
    assert action_to_position(flat_action(5, long_only=True), 5, long_only=True) == 0.0
    assert action_to_position(flat_action(3, long_only=True), 3, long_only=True) == 0.0


def test_config_loads_env_long_only_and_dataset_uses_synthetic():
    from marketzero.dataset import load_market_data
    cfg = Config.from_yaml(Config().resolved_path("configs/intra_4h_long.yaml"))
    assert cfg.env_long_only is True

    syn_cfg = Config(data_force_synthetic=True, data_synthetic_days=320, data_synthetic_seed=19)
    df, feats, logret, source = load_market_data(syn_cfg)
    assert source == "synthetic"
    assert len(df) == 320 and len(feats) == 320 and len(logret) == 320


def test_size_scale_shrinks_effective_position():
    mu = np.array([0.0, 0.0, 0.10])
    env = TradingEnv(np.zeros((3, 2)), mu, fee_rate=0.001, n_actions=3)
    env.reset(start=1, episode_len=1)
    _, r, _, info = env.step(2, size_scale=0.5)   # long at half size into +10%
    assert info["position"] == pytest.approx(0.5)
    # exact wealth math: half exposure earns log(1 + 0.5 * simple_return)
    expected = np.log(1.0 + 0.5 * np.expm1(0.10)) - 0.001 * 0.5
    assert r == pytest.approx(expected)


def test_fee_and_reward_math():
    # decide at close of day i; the newly chosen position earns mu[i+1]
    mu = np.array([0.0, 0.0, 0.10, -0.05])
    env = TradingEnv(np.zeros((4, 2)), mu, fee_rate=0.001, n_actions=3)
    env.reset(start=1, episode_len=2)
    _, r1, _, i1 = env.step(2)            # flat -> long into a +10% day
    assert r1 == pytest.approx(0.10 - 0.001)
    assert i1["position"] == 1
    _, r2, _, i2 = env.step(1)            # long -> flat into a -5% day
    assert r2 == pytest.approx(-0.001)     # flat: no market P&L, exit fee only
    assert i2["position"] == 0


def test_short_exposure():
    mu = np.array([0.0, 0.0, 0.10])
    env = TradingEnv(np.zeros((3, 2)), mu, fee_rate=0.0, n_actions=3)
    env.reset(start=1, episode_len=1)
    _, r, _, info = env.step(0)            # short into a +10% day
    # exact: simple return of the asset is expm1(0.10) = 10.517%; a full short
    # loses that in wealth terms -> log(1 - 0.10517), NOT the linear -mu
    assert r == pytest.approx(np.log(1.0 - np.expm1(0.10)))
    assert info["position"] == -1


def test_short_fat_tail_asymmetry():
    """A -46% simple move must NOT credit the short +62% log-growth.

    mu = log(1 - 0.46); true short simple profit is +46% -> log 0.378.
    The old linear form would have paid -mu = +0.616 (63% over-credit)."""
    mu = np.array([0.0, 0.0, float(np.log(0.54))])
    env = TradingEnv(np.zeros((3, 2)), mu, fee_rate=0.0, n_actions=3)
    env.reset(start=1, episode_len=1)
    _, r, _, _ = env.step(0)               # full short into the crash
    assert r == pytest.approx(np.log(1.46), rel=1e-9)
    assert r < 0.40                        # linear form would say +0.616


def test_full_long_is_exact():
    """For w=+1 the exact form reduces to mu identically."""
    rng = np.random.default_rng(0)
    mus = rng.normal(0, 0.03, size=50)
    env = TradingEnv(np.zeros((51, 2)), np.concatenate([[0.0], mus]),
                     fee_rate=0.0, n_actions=3)
    env.reset(start=1, episode_len=49)
    for k in range(49):
        _, r, done, info = env.step(2)     # always full long
        assert info["mu"] - r == pytest.approx(0.0, abs=1e-12)
        if done:
            break


def test_observation_contains_position():
    env = make_env()
    obs = env.reset(start=5, episode_len=10)
    assert obs[-1] == 0.0
    env.step(2)
    assert env.obs()[-1] == 1.0


def test_equity_and_drawdown_tracking():
    mu = np.array([0.0, 0.0, 0.0, 0.10, -0.30])
    env = TradingEnv(np.zeros((5, 2)), mu, fee_rate=0.0, n_actions=3)
    env.reset(start=2, episode_len=2)
    env.step(2)                            # long: +10%
    env.step(2)                            # long: -30%
    assert env.stats.equity == pytest.approx(np.exp(0.10 - 0.30))
    # peak = e^{0.10}, trough = e^{-0.20} -> dd = 1 - e^{-0.30}
    assert env.stats.max_drawdown == pytest.approx(1 - np.exp(-0.30))


def test_force_flat_locks_position():
    env = make_env()
    env.reset(start=2, episode_len=10)
    env.step(2)                             # go long
    env.force_flat()
    _, _, _, info = env.step(2)             # tries to go long again
    assert info["position"] == 0
    assert info["halted"] is True


def test_synthetic_data_shape():
    df = synthetic_daily(500, seed=3)
    assert len(df) == 500
    assert set(["open", "high", "low", "close", "volume"]) <= set(df.columns)
    assert (df["high"] >= df["low"]).all()


def test_windowed_observation():
    """Windowed obs = last W bars flattened + exposure; early bars zero-pad."""
    feats = np.arange(30 * 2, dtype=np.float32).reshape(30, 2)
    env = TradingEnv(feats, np.zeros(30), obs_window=4, n_actions=3)
    obs = env.reset(start=5, episode_len=3)
    assert obs.shape == (4 * 2 + 1,)
    win = obs[:-1].reshape(4, 2)
    assert (win[-1] == feats[5]).all()         # last bar of window = day 5
    assert (win[-4] == feats[2]).all()         # full 4-bar history available
    env2 = TradingEnv(feats, np.zeros(30), obs_window=4, n_actions=3)
    obs2 = env2.reset(start=1, episode_len=3)
    win2 = obs2[:-1].reshape(4, 2)
    assert (win2[:2] == 0).all()               # zero-padded before day 0
    assert (win2[3] == feats[1]).all()


def test_paper_cycle_rejects_long_only_mismatch(tmp_path):
    """paper_cycle must reject a checkpoint whose env_long_only disagrees with cfg."""
    from marketzero.models import MuZeroNet
    from marketzero.trainer import save_checkpoint
    from scripts.paper_live import paper_cycle

    ckpt_cfg = Config(env_n_actions=5, env_long_only=False, obs_window=2,
                      model_hidden=16, model_latent=8, model_support=5,
                      model_tx_layers=0, data_force_synthetic=True,
                      data_synthetic_days=120)
    net = MuZeroNet(obs_dim=2 * 16 + 1, n_actions=5, hidden=16, latent=8, support=5)
    ckpt = tmp_path / "old.pt"
    save_checkpoint(ckpt, net, ckpt_cfg, None)

    long_cfg = Config(env_n_actions=5, env_long_only=True, obs_window=2,
                      model_hidden=16, model_latent=8, model_support=5,
                      model_tx_layers=0, data_force_synthetic=True,
                      data_synthetic_days=120)
    with pytest.raises(ValueError, match="env_long_only"):
        paper_cycle(long_cfg, ckpt, tmp_path / "out", verbose=False)


def test_paper_cycle_rejects_synthetic_real_mix(tmp_path, monkeypatch):
    """paper_cycle must not reuse synthetic paper state on real data."""
    from marketzero.models import MuZeroNet
    from marketzero.trainer import save_checkpoint
    import scripts.paper_live as paper_live

    cfg = Config(env_n_actions=3, obs_window=2, model_hidden=16,
                 model_latent=8, model_support=5, model_tx_layers=1,
                 mcts_sims=4, data_force_synthetic=True,
                 data_synthetic_days=120, data_synthetic_seed=7)
    net = MuZeroNet(obs_dim=2 * 16 + 1, n_actions=3, hidden=16, latent=8,
                    support=5, window=2, n_feat=16, tx_layers=1)
    ckpt = tmp_path / "syn.pt"
    save_checkpoint(ckpt, net, cfg, None)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    orig_loader = paper_live.load_market_data
    df, feats, logret, _ = orig_loader(cfg)
    # Network-unavailable fallback returns "synthetic (network unavailable)"
    monkeypatch.setattr(
        paper_live,
        "load_market_data",
        lambda _c: (df, feats, logret, "synthetic (network unavailable)"),
    )
    state = paper_live.paper_cycle(cfg, ckpt, out_dir, verbose=False)
    assert state["is_synthetic"] is True

    # Simulate switching to real data while reusing the same state file
    monkeypatch.setattr(
        paper_live, "load_market_data", lambda _c: (df, feats, logret, "yahoo")
    )
    with pytest.raises(ValueError, match="source mismatch"):
        paper_live.paper_cycle(cfg, ckpt, out_dir, verbose=False)


def test_paper_trader_rejects_timeframe_mismatch(tmp_path):
    """PaperTrader must reject a --config whose data_timeframe disagrees with ckpt."""
    from marketzero.models import MuZeroNet
    from marketzero.paper import PaperTrader
    from marketzero.trainer import save_checkpoint

    ckpt_cfg = Config(data_timeframe="1h", obs_window=2, model_hidden=16,
                      model_latent=8, model_support=5, model_tx_layers=1)
    net = MuZeroNet(obs_dim=2 * 16 + 1, n_actions=3, hidden=16, latent=8,
                    support=5, window=2, n_feat=16, tx_layers=1)
    ckpt = tmp_path / "m1h.pt"
    save_checkpoint(ckpt, net, ckpt_cfg, None)

    other_cfg = Config(data_timeframe="15m", obs_window=2, model_hidden=16,
                       model_latent=8, model_support=5, model_tx_layers=1)
    with pytest.raises(ValueError, match="data_timeframe"):
        PaperTrader(ckpt, other_cfg)



