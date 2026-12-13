"""Tests for Phase 2 Stochastic MuZero: afterstate/chance networks, alternating
decision/chance-node MCTS, expectimax backup, training losses, and checkpoints."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from marketzero.buffer import ReplayBuffer
from marketzero.config import Config
from marketzero.mcts import Node, backpropagate, run_mcts
from marketzero.models import MuZeroNet
from marketzero.trainer import MuZeroTrainer, load_checkpoint, save_checkpoint


class _FakeGame:
    def __init__(self, obs_dim: int, n_actions: int, T: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.obs = [rng.standard_normal(obs_dim).astype(np.float32) for _ in range(T)]
        self.actions = rng.integers(0, n_actions, T).tolist()
        self.rewards = rng.normal(0.0, 0.01, T).tolist()
        pols = rng.dirichlet(np.ones(n_actions), size=T)
        self.policies = [pols[i] for i in range(T)]
        self.root_values = rng.normal(0.0, 0.1, T).tolist()
        self.returns = list(np.cumsum(self.rewards[::-1])[::-1])
        self.mus = rng.normal(0.0, 0.015, T).tolist()
        self.scales = [1.0] * T

    def __len__(self):
        return len(self.rewards)


def test_stochastic_muzero_networks_and_straight_through_grad():
    torch.manual_seed(0)
    net = MuZeroNet(obs_dim=8, n_actions=3, hidden=32, latent=16, support=5,
                    reward_scale=10.0, chance_codes=6)
    assert net.is_stochastic is True

    obs = torch.randn(4, 8)
    p0, v0, r0, s0 = net.initial_inference(obs)
    assert p0.shape == (4, 3) and v0.shape == (4,) and s0.shape == (4, 16)
    assert torch.all(r0 == 0.0)

    c_logits, af_v, af = net.afterstate_inference(s0, torch.tensor([0, 1, 2, 1]))
    assert c_logits.shape == (4, 6) and af_v.shape == (4,) and af.shape == (4, 16)

    p1, v1, r1, s1 = net.chance_inference(af, torch.tensor([0, 2, 5, 1]))
    assert p1.shape == (4, 3) and v1.shape == (4,) and r1.shape == (4,) and s1.shape == (4, 16)
    # Single-item inference also works
    c_l1, af_v1, af1 = net.afterstate_inference(s0[0], 1)
    assert c_l1.shape == (6,) and af_v1.dim() == 0 and af1.shape == (16,)

    # Straight-through encoder produces exact one-hot forward, ignores trailing
    # agent position obs[..., -1], and flows non-zero grads backward
    obs_diff_pos = obs.clone()
    obs_diff_pos[:, -1] = -obs_diff_pos[:, -1] + 2.5
    c_st, c_hard, c_probs = net.encode_chance(obs)
    c_st2, c_hard2, c_probs2 = net.encode_chance(obs_diff_pos)
    assert torch.allclose(c_probs, c_probs2)
    assert torch.allclose(c_hard, c_hard2)
    assert torch.allclose(c_st, c_hard)
    assert torch.allclose(c_hard.sum(dim=-1), torch.ones(4))
    loss = (c_st * torch.arange(6, dtype=torch.float32)).sum()
    loss.backward()
    grads = [p.grad for p in net.chance_enc.parameters() if p.grad is not None]
    assert len(grads) > 0 and any(g.abs().sum().item() > 0 for g in grads)


def test_stochastic_backpropagate_does_not_double_discount_afterstates():
    root = Node(is_chance=False)
    af = Node(is_chance=True)
    af.reward = 0.0
    s1 = Node(is_chance=False)
    s1.reward = 0.25

    backpropagate([root, af, s1], value=0.5, gamma=0.9)
    expected = 0.25 + 0.9 * 0.5
    assert s1.q() == pytest.approx(0.5)
    assert af.q() == pytest.approx(expected)
    assert root.q() == pytest.approx(expected)


def test_stochastic_mcts_alternates_decision_and_chance_nodes():
    torch.manual_seed(1)
    cfg = Config(mcts_sims=32, mcts_eval_sims=32, mcts_max_depth=3,
                 mcts_leaf_batch=4, model_chance_codes=4)
    net = MuZeroNet(obs_dim=8, n_actions=3, hidden=24, latent=12, support=5,
                    chance_codes=4)
    obs = np.zeros(8, dtype=np.float32)

    r1 = run_mcts(net, obs, cfg, training=False)
    r2 = run_mcts(net, obs, cfg, training=False)
    assert r1["action"] == r2["action"]
    assert np.allclose(r1["policy"], r2["policy"])
    assert r1["visits"].sum() == 32
    assert r1["policy"].sum() == pytest.approx(1.0)

    root = r1["root"]
    assert root.is_chance is False and root.depth == 0
    for af in root.children.values():
        assert af.is_chance is True and af.depth == 0
        if af.expanded:
            assert len(af.children) == 4
            for dec in af.children.values():
                assert dec.is_chance is False and dec.depth == 1
                if dec.expanded:
                    assert len(dec.children) == 3
                    for af2 in dec.children.values():
                        assert af2.is_chance is True and af2.depth == 1


def test_stochastic_mcts_chance_nodes_compute_expectation_not_max():
    """Chance nodes must weight outcomes by P(c|afterstate), not maximize Q over nature."""

    class TwoOutcomeMockNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n_actions = 2
            self.chance_codes = 2
            self.is_stochastic = True
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def initial_inference(self, obs):
            # Equal action priors
            return (
                torch.zeros(1, 2),
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1, 4),
            )

        def afterstate_inference(self, states, acts):
            B = states.shape[0]
            # Action 0 -> safe 0.5/0.5 with rewards (+0.4, +0.4) -> E = +0.4
            # Action 1 -> skewed 0.2/0.8 with rewards (+1.0, -0.5) -> E = -0.2
            c_logits = torch.zeros(B, 2)
            af_v = torch.zeros(B)
            af = torch.zeros(B, 4)
            for i, a in enumerate(acts.tolist()):
                af[i, 0] = float(a)
                if a == 0:
                    c_logits[i] = torch.tensor([0.0, 0.0])          # 0.5 / 0.5
                    af_v[i] = 0.4
                else:
                    c_logits[i] = torch.tensor([np.log(0.2), np.log(0.8)])  # 0.2 / 0.8
                    af_v[i] = -0.2
            return c_logits, af_v, af

        def chance_inference(self, afs, codes):
            B = afs.shape[0]
            p = torch.zeros(B, 2)
            v = torch.zeros(B)
            r = torch.zeros(B)
            s_next = torch.zeros(B, 4)
            for i, c in enumerate(codes.tolist()):
                a = int(round(afs[i, 0].item()))
                if a == 0:
                    r[i] = 0.4
                else:
                    r[i] = 1.0 if c == 0 else -0.5
            return p, v, r, s_next

    cfg = Config(mcts_sims=64, mcts_eval_sims=64, mcts_max_depth=1,
                 mcts_leaf_batch=1, env_gamma=0.0)
    res = run_mcts(TwoOutcomeMockNet(), np.zeros(4, dtype=np.float32), cfg, training=False)
    # Optimistic max-over-chance would pick action 1 (+1.0 > +0.4);
    # true Stochastic MuZero picks action 0 (+0.4 > -0.2).
    assert res["action"] == 0
    assert res["root"].children[0].q() > res["root"].children[1].q()

    # Batched wave selection (mcts_leaf_batch > 1) must still balance equal-prior chance branches
    cfg_batched = Config(mcts_sims=64, mcts_eval_sims=64, mcts_max_depth=2,
                         mcts_leaf_batch=8, env_gamma=0.0)
    res_b = run_mcts(TwoOutcomeMockNet(), np.zeros(4, dtype=np.float32),
                     cfg_batched, training=False)
    af0 = res_b["root"].children[0]
    assert af0.expanded
    v0, v1 = af0.children[0].visit_count, af0.children[1].visit_count
    assert abs(v0 - v1) <= 2, f"batched chance visits skewed: {v0} vs {v1}"


def test_stochastic_muzero_train_step_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    cfg = Config(
        env_n_actions=3,
        obs_window=0,
        model_hidden=24,
        model_latent=12,
        model_support=5,
        model_chance_codes=6,
        train_batch_size=8,
        train_unroll=3,
        train_consistency_w=0.2,
        train_action_augment=0.5,
        mcts_eval_sims=16,
    )
    net = MuZeroNet(obs_dim=8, n_actions=3, hidden=24, latent=12, support=5,
                    chance_codes=6)
    buf = ReplayBuffer(seed=0)
    buf.append(_FakeGame(8, 3, T=24, seed=0))

    trainer = MuZeroTrainer(net, cfg)
    before = {
        k: v.detach().clone()
        for k, v in net.named_parameters()
        if k.startswith(("after_dyn", "after_pred", "stoch_dyn", "chance_enc"))
    }
    losses = trainer.train_step(buf)
    for key in ("policy", "value", "reward", "afterstate_value", "chance",
                "consistency", "augment", "total"):
        assert key in losses and np.isfinite(losses[key])

    # Every Stochastic MuZero submodule must receive non-zero updates
    for prefix in ("after_dyn", "after_pred", "stoch_dyn", "chance_enc"):
        changed = any(
            not torch.equal(before[k], v.detach())
            for k, v in net.named_parameters()
            if k.startswith(prefix)
        )
        assert changed, f"{prefix} parameters did not update"

    # Checkpoint roundtrip preserves Stochastic MuZero decisions
    ckpt = tmp_path / "stoch_mz.pt"
    save_checkpoint(ckpt, net, cfg, None)
    net2, cfg2, _ = load_checkpoint(ckpt)
    assert net2.is_stochastic is True and net2.chance_codes == 6
    assert cfg2.model_chance_codes == 6
    obs = np.zeros(8, dtype=np.float32)
    r1 = run_mcts(net, obs, cfg, training=False)
    r2 = run_mcts(net2, obs, cfg2, training=False)
    assert r1["action"] == r2["action"]
    assert np.allclose(r1["policy"], r2["policy"])


def test_scenario_q_uses_stochastic_dynamics_not_untrained_dyn():
    from marketzero.kronos import scenario_q

    class _StubSampler:
        def sample(self, _ctx, n_scenarios, horizon):
            return np.full((n_scenarios, horizon), 0.005, dtype=np.float64)

    torch.manual_seed(0)
    cfg = Config(env_n_actions=3, model_chance_codes=4)
    net = MuZeroNet(obs_dim=8, n_actions=3, hidden=16, latent=8, support=5,
                    chance_codes=4)

    def _boom(*_args, **_kwargs):
        raise AssertionError("scenario_q must not call untrained net.dyn when is_stochastic")

    net.dyn.forward = _boom
    q = scenario_q(net, np.zeros(8, dtype=np.float32), [0, 1, 2],
                   _StubSampler(), None, 3, 4, cfg)
    assert set(q.keys()) == {0, 1, 2}
    assert all(np.isfinite(v) for v in q.values())

