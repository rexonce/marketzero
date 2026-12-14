"""MuZero networks: representation h, dynamics g, prediction f.

Values and rewards are predicted as categorical distributions over a
discretized support of 2*support+1 bins spanning [-1, 1]; scalars are encoded
as two-hot linear interpolations of adjacent bins and decoded as the softmax
expectation. Cross-entropy on a bounded support is far more stable than MSE
on raw scalars and handles multi-modal targets (see docs/DEEP_DIVE.md §3.2).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ support
def support_grid(support: int, device=None) -> torch.Tensor:
    return torch.linspace(-support, support, 2 * support + 1, device=device) / support


def scalar_to_two_hot(x: torch.Tensor, support: int) -> torch.Tensor:
    """Encode scalars in [-1, 1] as two-hot distributions over the grid."""
    x = x.clamp(-0.999, 0.999)
    n = 2 * support + 1
    pos = (x + 1.0) * 0.5 * (n - 1)          # fractional bin index
    lo = pos.floor().long()
    frac = pos - lo.float()
    out = torch.zeros(*x.shape, n, device=x.device)
    out.scatter_(-1, lo.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
    out.scatter_add_(-1, (lo + 1).clamp(max=n - 1).unsqueeze(-1), frac.unsqueeze(-1))
    return out


def logits_to_scalar(logits: torch.Tensor, support: int) -> torch.Tensor:
    grid = support_grid(support, device=logits.device)
    return (F.softmax(logits, dim=-1) * grid).sum(dim=-1)


def two_hot_numpy(x: float, support: int) -> np.ndarray:
    t = scalar_to_two_hot(torch.tensor([float(x)]), support)
    return t[0].numpy()


def scalar_transform(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Canonical MuZero invertible scalar squash, preserving small values while
    compressing large tails into a bounded representation. Computed in float64
    because sqrt(1+x)-1 is ill-conditioned for trading-scale small x."""
    xx = x.double()
    out = torch.sign(xx) * (torch.sqrt(torch.abs(xx) + 1.0) - 1.0) + eps * xx
    return out.to(dtype=x.dtype)


def inverse_scalar_transform(y: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Exact inverse of scalar_transform, computed in float64 because the
    numerator is numerically ill-conditioned near zero in float32."""
    yy = y.double()
    disc = torch.sqrt(1.0 + 4.0 * eps * (torch.abs(yy) + 1.0 + eps))
    out = torch.sign(yy) * (((disc - 1.0) / (2.0 * eps)) ** 2 - 1.0)
    return out.to(dtype=y.dtype)


# ------------------------------------------------------------------ networks
class RepresentationNet(nn.Module):
    """h(obs) -> latent state (flat observation vector)."""

    def __init__(self, obs_dim: int, hidden: int, latent: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, obs):
        return self.net(obs)


class TransformerRepresentation(nn.Module):
    """h(obs) -> latent state for windowed observations.

    The observation is a W x F window of per-bar features plus the current
    exposure, flattened to (W*F + 1). Each bar becomes a token; the account
    state is injected as a broadcast embedding (blueprint §7), and attention
    over bars lets the model locate regime structure without hand-coding."""

    def __init__(self, n_feat: int, window: int, hidden: int, latent: int,
                 n_layers: int = 2, n_heads: int = 4, account_dim: int = 1):
        super().__init__()
        self.n_feat, self.window = n_feat, window
        self.token = nn.Linear(n_feat, hidden)
        self.pos_emb = nn.Parameter(torch.zeros(1, window, hidden))
        self.acct = nn.Linear(max(1, int(account_dim)), hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 2,
            batch_first=True, norm_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, obs):
        B = obs.shape[0]
        x = obs[:, : self.window * self.n_feat].reshape(B, self.window, self.n_feat)
        w = obs[:, self.window * self.n_feat:]
        t = self.token(x) + self.pos_emb + self.acct(w).unsqueeze(1)
        h = self.encoder(t)
        return self.head(h.mean(dim=1))


class DynamicsNet(nn.Module):
    """g(latent, action_onehot) -> (next latent, reward logits)."""

    def __init__(self, latent: int, n_actions: int, hidden: int, support: int):
        super().__init__()
        self.latent, self.n_actions = latent, n_actions
        self.body = nn.Sequential(
            nn.Linear(latent + n_actions, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head_state = nn.Linear(hidden, latent)
        self.head_reward = nn.Linear(hidden, 2 * support + 1)

    def forward(self, state, action_onehot):
        h = self.body(torch.cat([state, action_onehot], dim=-1))
        return self.head_state(h), self.head_reward(h)


class PredictionNet(nn.Module):
    """f(latent) -> (policy logits, value logits)."""

    def __init__(self, latent: int, n_actions: int, hidden: int, support: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head_policy = nn.Linear(hidden, n_actions)
        self.head_value = nn.Linear(hidden, 2 * support + 1)

    def forward(self, state):
        h = self.body(state)
        return self.head_policy(h), self.head_value(h)


class AfterstateDynamicsNet(nn.Module):
    """Stochastic MuZero deterministic afterstate transition: g_after(s, a) -> afterstate."""

    def __init__(self, latent: int, n_actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent + n_actions, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, latent),
        )

    def forward(self, state: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action_onehot], dim=-1))


class AfterstatePredictionNet(nn.Module):
    """Stochastic MuZero afterstate prediction: f_after(af) -> (chance_logits, q_logits)."""

    def __init__(self, latent: int, chance_codes: int, hidden: int, support: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head_chance = nn.Linear(hidden, chance_codes)
        self.head_value = nn.Linear(hidden, 2 * support + 1)

    def forward(self, afterstate: torch.Tensor):
        h = self.body(afterstate)
        return self.head_chance(h), self.head_value(h)


class ChanceEncoder(nn.Module):
    """Training-only encoder mapping realized next observation -> discrete chance code.

    Uses a straight-through one-hot estimator (Stochastic MuZero, ICLR 2022) so
    the forward pass emits an exact discrete code while gradients flow smoothly
    through the softmax probabilities.
    """

    def __init__(self, obs_dim: int, chance_codes: int, hidden: int):
        super().__init__()
        self.chance_codes = chance_codes
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, chance_codes),
        )

    def embedding(self, obs_next: torch.Tensor) -> torch.Tensor:
        return self.net(obs_next)

    def forward(self, obs_next: torch.Tensor):
        logits = self.embedding(obs_next)
        probs = F.softmax(logits, dim=-1)
        idx = probs.argmax(dim=-1)
        hard = F.one_hot(idx, self.chance_codes).float()
        c_st = hard - probs.detach() + probs
        return c_st, hard, probs


class MuZeroNet(nn.Module):
    """The complete MuZero / Stochastic MuZero model with batched inference helpers.

    Windowed mode (window > 1): obs is a flattened (window * n_feat + 1)
    vector and h is a transformer encoder over bar tokens.
    Flat mode (window <= 1): obs is a (n_feat + 1) vector and h is an MLP.
    Stochastic mode (chance_codes > 0): factors transitions into deterministic
    afterstates g_after(s, a) and stochastic chance steps g_stoch(af, c)."""

    def __init__(self, obs_dim: int, n_actions: int = 3,
                 hidden: int = 128, latent: int = 64, support: int = 10,
                 window: int = 0, n_feat: int = 0, tx_layers: int = 2,
                 reward_scale: float = 1.0, chance_codes: int = 0,
        scalar_transform_enabled: bool = False):
        super().__init__()
        self.n_actions = n_actions
        self.support = support
        self.window = window
        self.obs_dim = obs_dim
        self.reward_scale = reward_scale   # reward targets are trained in
                                           # scaled units; inference unscales
        self.chance_codes = max(0, int(chance_codes))
        self.scalar_transform_enabled = bool(scalar_transform_enabled)
        self.n_feat = n_feat if n_feat else obs_dim - 1
        self.account_dim = max(1, obs_dim - window * n_feat) if window > 1 else 1
        if window > 1:
            self.rep = TransformerRepresentation(
                n_feat, window, hidden, latent, n_layers=tx_layers,
                account_dim=self.account_dim,
            )
        else:
            self.rep = RepresentationNet(obs_dim, hidden, latent)
        self.dyn = DynamicsNet(latent, n_actions, hidden, support)
        self.pred = PredictionNet(latent, n_actions, hidden, support)
        if self.chance_codes > 0:
            self.after_dyn = AfterstateDynamicsNet(latent, n_actions, hidden)
            self.after_pred = AfterstatePredictionNet(latent, self.chance_codes, hidden, support)
            self.stoch_dyn = DynamicsNet(latent, self.chance_codes, hidden, support)
            # Strip the complete endogenous account block (stance/position/holdings),
            # not just one trailing scalar, so chance codes encode exogenous market
            # movement rather than the executed action or portfolio state.
            self._chance_in_dim = max(1, obs_dim - self.account_dim)
            self.chance_enc = ChanceEncoder(self._chance_in_dim, self.chance_codes, hidden)
        else:
            self.after_dyn = None
            self.after_pred = None
            self.stoch_dyn = None
            self._chance_in_dim = 0
            self.chance_enc = None
        # EfficientZero temporal-consistency heads: training-only, never used
        # in planning. proj maps latents into the comparison space, predictor
        # is the asymmetric stop-grad breaker (SimSiam-style).
        self.cons_proj = nn.Sequential(
            nn.Linear(latent, latent), nn.ReLU(), nn.Linear(latent, latent))
        self.cons_pred = nn.Sequential(
            nn.Linear(latent, latent), nn.ReLU(), nn.Linear(latent, latent))

    @property
    def is_stochastic(self) -> bool:
        return self.chance_codes > 0

    def encode_chance(self, obs_next: torch.Tensor):
        assert self.chance_enc is not None, "chance_enc requires chance_codes > 0"
        mkt = obs_next[..., :self._chance_in_dim]
        return self.chance_enc(mkt)

    def chance_embedding(self, obs_next: torch.Tensor) -> torch.Tensor:
        assert self.chance_enc is not None, "chance_enc requires chance_codes > 0"
        return self.chance_enc.embedding(obs_next[..., :self._chance_in_dim])

    def consistency_target(self, latent: torch.Tensor) -> torch.Tensor:
        return self.cons_proj(latent)

    def consistency_predict(self, latent: torch.Tensor) -> torch.Tensor:
        return self.cons_pred(self.cons_proj(latent))

    def _decode_scalar(self, logits: torch.Tensor) -> torch.Tensor:
        """Decode a categorical scalar to raw environment units."""
        x = logits_to_scalar(logits, self.support)
        if self.scalar_transform_enabled:
            x = inverse_scalar_transform(x)
        return x / max(self.reward_scale, 1e-9)

    # -- inference ------------------------------------------------------------
    def initial_inference(self, obs: torch.Tensor):
        """Root inference: returns (policy_logits, value, reward=0, latent)."""
        s = self.rep(obs)
        p_logits, v_logits = self.pred(s)
        value = self._decode_scalar(v_logits)
        return p_logits, value, torch.zeros_like(value), s

    def afterstate_inference(self, state: torch.Tensor, action):
        """Stochastic MuZero decision -> afterstate step:
        returns (chance_logits, afterstate_value, afterstate)."""
        assert self.is_stochastic, "afterstate_inference requires chance_codes > 0"
        single = state.dim() == 1
        if single:
            state = state.unsqueeze(0)
        if isinstance(action, int):
            action = torch.full((state.shape[0],), action,
                                dtype=torch.long, device=state.device)
        onehot = F.one_hot(action.to(state.device), self.n_actions).float()
        af = self.after_dyn(state, onehot)
        c_logits, v_logits = self.after_pred(af)
        value = self._decode_scalar(v_logits)
        if single:
            return c_logits[0], value[0], af[0]
        return c_logits, value, af

    def chance_inference(self, afterstate: torch.Tensor, chance_code):
        """Stochastic MuZero afterstate + chance -> next decision step:
        returns (policy_logits, value, reward, next_state)."""
        assert self.is_stochastic, "chance_inference requires chance_codes > 0"
        single = afterstate.dim() == 1
        if single:
            afterstate = afterstate.unsqueeze(0)
        if isinstance(chance_code, int):
            chance_code = torch.full((afterstate.shape[0],), chance_code,
                                     dtype=torch.long, device=afterstate.device)
        onehot = F.one_hot(chance_code.to(afterstate.device), self.chance_codes).float()
        s_next, r_logits = self.stoch_dyn(afterstate, onehot)
        p_logits, v_logits = self.pred(s_next)
        value = self._decode_scalar(v_logits)
        reward = self._decode_scalar(r_logits)
        if single:
            return p_logits[0], value[0], reward[0], s_next[0]
        return p_logits, value, reward, s_next

    def recurrent_inference(self, state: torch.Tensor, action):
        """One g+f step from a latent state. `action` is an int for a single
        transition or a 1-D tensor of ints for a batch of transitions.

        When `is_stochastic` is True, falls back to the most probable chance
        outcome so legacy callers keep working seamlessly."""
        if self.is_stochastic:
            c_logits, _, af = self.afterstate_inference(state, action)
            best_c = c_logits.argmax(dim=-1)
            if af.dim() == 1:
                return self.chance_inference(af, int(best_c.item()))
            return self.chance_inference(af, best_c)
        single = state.dim() == 1
        if single:
            state = state.unsqueeze(0)
        if isinstance(action, int):
            action = torch.full((state.shape[0],), action,
                                dtype=torch.long, device=state.device)
        onehot = F.one_hot(action.to(state.device), self.n_actions).float()
        s_next, r_logits = self.dyn(state, onehot)
        p_logits, v_logits = self.pred(s_next)
        value = self._decode_scalar(v_logits)
        reward = self._decode_scalar(r_logits)
        if single:
            return p_logits[0], value[0], reward[0], s_next[0]
        return p_logits, value, reward, s_next

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
