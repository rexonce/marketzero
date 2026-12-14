"""Tests for the EfficientZero consistency loss and reward scaling."""
import numpy as np
import pytest
import torch

from marketzero.actor import play_episode
from marketzero.buffer import ReplayBuffer
from marketzero.config import Config
from marketzero.environment import TradingEnv
from marketzero.models import MuZeroNet, scalar_to_two_hot, logits_to_scalar
from marketzero.trainer import MuZeroTrainer


def make_net(cfg):
    return MuZeroNet(obs_dim=64 * 4 + 1, n_actions=5, hidden=64, latent=32,
                     window=64, n_feat=4,
                     reward_scale=cfg.train_reward_scale)


def test_reward_scale_unscales_at_inference():
    """A net trained so the reward head outputs scaled-unit two-hot logits
    must decode to raw units in recurrent_inference."""
    cfg = Config()
    cfg.train_reward_scale = 50.0
    net = make_net(cfg)
    # force the reward head to represent a scaled value of +25 (raw +0.5)
    with torch.no_grad():
        final = net.dyn.head_reward
        final.weight.zero_()
        final.bias.zero_()
        # put all mass on the two-hot bins for scaled +0.5 -> raw 0.01
        scaled_val = 0.5
        n = net.support
        pos = (scaled_val + 1) / 2 * (2 * n)
        lo = int(np.floor(pos))
        final.bias[lo] = 40.0 * (1 - (pos - lo))
        final.bias[min(lo + 1, 2 * n)] = 40.0 * (pos - lo)
    s = torch.randn(4, 32)
    acts = torch.randint(0, 5, (4,))
    _, _, r, _ = net.recurrent_inference(s, acts)
    assert float(r[0]) == pytest.approx(scaled_val / 50.0, abs=0.02)


def test_value_uses_same_raw_units_as_reward_at_inference():
    """Regression: MCTS adds reward + gamma*value, so both heads must decode
    through the identical fixed scale. Previously rewards were raw units while
    values remained network-normalized units, distorting the search objective."""
    cfg = Config()
    cfg.train_reward_scale = 50.0
    net = make_net(cfg)
    scaled_val = 0.5
    n = net.support
    pos = (scaled_val + 1) / 2 * (2 * n)
    lo = int(np.floor(pos))
    frac = pos - lo
    with torch.no_grad():
        final = net.pred.head_value
        final.weight.zero_()
        final.bias.zero_()
        final.bias[lo] = 40.0 * (1 - frac)
        final.bias[min(lo + 1, 2 * n)] = 40.0 * frac
    obs = torch.randn(2, net.obs_dim)
    _, v, _, _ = net.initial_inference(obs)
    assert float(v[0]) == pytest.approx(scaled_val / 50.0, abs=0.02)


def test_consistency_loss_finite_and_present():
    cfg = Config()
    cfg.train_reward_scale = 50.0
    cfg.train_consistency_w = 1.0
    cfg.train_batch_size = 16
    cfg.mcts_sims = 4
    cfg.mcts_leaf_batch = 2
    net = make_net(cfg)
    rng = np.random.default_rng(0)
    feats = np.random.randn(300, 4).astype(np.float32)
    mu = np.random.randn(300) * 0.01
    env = TradingEnv(feats, mu, fee_rate=0.001, n_actions=5, obs_window=64)
    buf = ReplayBuffer(capacity=4, seed=0)
    for _ in range(2):
        buf.append(play_episode(env, net, cfg, rng, training=True, episode_len=48), 1.0)
    trainer = MuZeroTrainer(net, cfg)
    losses = trainer.train_epochs(buf, 2)
    assert np.isfinite(losses["consistency"])
    assert losses["consistency"] > 0.0   # random net is inconsistent
    assert np.isfinite(losses["total"])


def test_consistency_off_by_default():
    cfg = Config()
    assert cfg.train_consistency_w == 0.0
    assert cfg.train_reward_scale == 1.0


def test_scaled_targets_saturation_behavior():
    """Scaled rewards beyond +-1 clip into the support edge bins; small
    rewards spread across interior bins with correct expectation."""
    x = torch.tensor([0.4, -0.4, 5.0])   # scaled units
    th = scalar_to_two_hot(x, 10)
    back = logits_to_scalar(torch.log(th + 1e-12), 10)
    assert float(back[0]) == pytest.approx(0.4, abs=0.06)
    assert float(back[1]) == pytest.approx(-0.4, abs=0.06)
    # saturated values clip into the +-1 edge
    assert float(back[2]) <= 1.0


def test_scalar_transform_roundtrip_and_tail_preservation():
    from marketzero.models import scalar_transform, inverse_scalar_transform
    x = torch.tensor([0.0, 0.001, -0.01, 0.1, 1.0, -3.0, 10.0])
    y = inverse_scalar_transform(scalar_transform(x))
    torch.testing.assert_close(y, x, rtol=1e-5, atol=1e-6)


def test_transformed_reward_decodes_large_scaled_values_without_hard_unit_clip():
    cfg = Config()
    cfg.train_reward_scale = 50.0
    net = MuZeroNet(obs_dim=64 * 4 + 1, n_actions=5, hidden=64, latent=32,
                    window=64, n_feat=4, reward_scale=cfg.train_reward_scale,
                    scalar_transform_enabled=True)
    from marketzero.models import scalar_transform
    scaled_val = torch.tensor(2.0)
    tv = float(scalar_transform(scaled_val))
    n = net.support
    pos = (tv + 1) / 2 * (2 * n)
    lo = int(np.floor(pos))
    frac = pos - lo
    with torch.no_grad():
        final = net.dyn.head_reward
        final.weight.zero_()
        final.bias.zero_()
        final.bias[lo] = 40.0 * (1 - frac)
        final.bias[min(lo + 1, 2 * n)] = 40.0 * frac
    s = torch.randn(2, 32)
    acts = torch.randint(0, 5, (2,))
    _, _, r, _ = net.recurrent_inference(s, acts)
    assert float(r[0]) == pytest.approx(2.0 / 50.0, abs=0.01)


def test_shipped_scalar_support_distinguishes_large_but_plausible_returns():
    """5% and 10% bar outcomes must not collapse into the same categorical label."""
    import yaml
    from marketzero.models import scalar_transform, scalar_to_two_hot
    raw_cfg = yaml.safe_load(open("configs/super_crypto_4h.yaml", encoding="utf-8"))
    scale = float(raw_cfg["train_reward_scale"])
    support = int(raw_cfg["model_support"])
    x = torch.tensor([0.05 * scale, 0.10 * scale])
    enc = scalar_to_two_hot(scalar_transform(x), support)
    assert not torch.allclose(enc[0], enc[1])
    # Typical 0.5%-1% trading outcomes still occupy distinct interior bins.
    x_small = torch.tensor([0.005 * scale, 0.010 * scale])
    enc_small = scalar_to_two_hot(scalar_transform(x_small), support)
    assert not torch.allclose(enc_small[0], enc_small[1])
