import numpy as np
import pytest

from marketzero import metrics as M
from marketzero.config import Config
from marketzero.evaluate import walk_forward_windows
from marketzero.kronos import BootstrapScenarioSampler


def test_metrics_on_known_sequences():
    # rewards are log-returns: +1% log daily for 100 days -> equity = e^1
    r = np.full(100, 0.01)
    assert M.total_return(r) == pytest.approx(np.e - 1.0, rel=1e-9)
    assert M.max_drawdown(r) == pytest.approx(0.0)
    # constant positive stream has zero std -> sharpe guard returns 0
    assert M.sharpe(r) == 0.0
    # drawdown: +50% then -50% in log terms
    r2 = np.array([np.log(1.5), np.log(0.5)])
    assert M.max_drawdown(r2) == pytest.approx(0.5)


def test_drawdown_counts_initial_loss_and_sortino_uses_all_periods():
    r = np.array([-0.10, 0.0, 0.0])
    assert M.max_drawdown(r) == pytest.approx(1.0 - np.exp(-0.10))
    excess = r
    expected_dd = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    assert M.sortino(r) == pytest.approx(np.sqrt(365) * excess.mean() / expected_dd)


def test_summary_keys():
    s = M.summary(np.random.default_rng(0).normal(0.001, 0.02, 300))
    assert {"total_return", "cagr", "sharpe", "max_drawdown", "hit_rate"} <= set(s)


def test_walk_forward_windows_respect_purge():
    cfg = Config()
    cfg.eval_train_window = 730
    cfg.eval_test_window = 90
    cfg.eval_purge = 10
    wins = list(walk_forward_windows(2000, cfg))
    assert len(wins) >= 2
    for ts_, te_, vs, ve in wins:
        assert vs - te_ == cfg.eval_purge          # embargo gap before test
        assert ve - vs == cfg.eval_test_window     # exact test width
        assert te_ - ts_ >= 252                    # at least a year to fit


def test_bootstrap_scenarios():
    mu = np.random.default_rng(2).normal(0.001, 0.02, 400)
    s = BootstrapScenarioSampler(block_len=20, seed=5)
    paths = s.sample(mu, n_scenarios=32, horizon=15)
    assert paths.shape == (32, 15)
    assert np.isfinite(paths).all()
    # block structure means consecutive draws can repeat history verbatim
    assert not np.allclose(paths[0], paths[1])


def test_chance_rerank_bounded_and_causal():
    """Scenario rerank may shift a weak visit leader, never a strong one."""
    from marketzero.evaluate import _chance_rerank
    from marketzero.models import MuZeroNet

    cfg = Config()
    cfg.mcts_chance_scenarios = 4
    cfg.mcts_chance_horizon = 3
    cfg.obs_window = 0           # flat-obs mode for a tiny net
    net = MuZeroNet(obs_dim=4, n_actions=3, hidden=32, latent=16, support=5)
    obs = np.zeros(4, dtype=np.float32)
    sampler = BootstrapScenarioSampler(seed=3)
    mu = np.random.default_rng(1).normal(0.0, 0.02, 300)

    # dominant leader (90% of visits) -> cannot be overridden at weight 0.25
    res = {"action": 2, "visits": np.array([1.0, 1.0, 18.0]), "policy": None}
    assert _chance_rerank(net, obs, res, sampler, mu, cfg) == 2

    # near-tie -> scenarios are allowed to break it
    res["visits"] = np.array([5.9, 6.0, 6.1])
    a = _chance_rerank(net, obs, res, sampler, mu, cfg)
    assert 0 <= a < 3


def test_kronos_bar_step_and_scenario_q_semantics():
    import pandas as pd
    from marketzero.kronos import _infer_bar_step, scenario_q
    from marketzero.models import MuZeroNet

    assert _infer_bar_step(pd.date_range("2024-01-01", periods=10, freq="4h")) == pd.Timedelta(hours=4)
    assert _infer_bar_step(pd.date_range("2024-01-01", periods=10, freq="15min")) == pd.Timedelta(minutes=15)
    assert _infer_bar_step(pd.date_range("2024-01-01", periods=1, freq="D")) == pd.Timedelta(days=1)

    class ConstSampler:
        def sample(self, _ctx, n, h):
            return np.full((n, h), 0.10, dtype=np.float64)

    cfg = Config(env_n_actions=5, env_long_only=True, env_fee_rate=0.001,
                 env_slippage_rate=0.002, obs_window=0)
    net = MuZeroNet(obs_dim=4, n_actions=5, hidden=16, latent=8, support=5)
    obs = np.zeros(4, dtype=np.float32)  # starts flat (obs[-1] == 0.0)
    q = scenario_q(net, obs, list(range(5)), ConstSampler(), None, horizon=1, n_scenarios=2, cfg=cfg)
    assert q[0] == pytest.approx(0.0)  # action 0 is flat in long_only mode
    assert q[4] == pytest.approx(0.10 - 0.003)  # full long pays fee + slippage
