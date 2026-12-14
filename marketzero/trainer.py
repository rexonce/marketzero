"""MuZero trainer: unroll the learned dynamics K steps, match predictions
against stored search policies, observed rewards and discounted returns."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from .buffer import ReplayBuffer
from .config import Config
from .models import MuZeroNet, scalar_to_two_hot, scalar_transform


class MuZeroTrainer:
    def __init__(self, net: MuZeroNet, cfg: Config):
        self.net = net
        self.cfg = cfg
        self.opt = torch.optim.AdamW(net.parameters(), lr=cfg.train_lr,
                                     weight_decay=cfg.train_weight_decay)
        self.value_scale = 1.0      # legacy API only; targets use train_reward_scale
        self.step_count = 0

    # ------------------------------------------------------------------ core
    def _scalar_target(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self.cfg, "train_scalar_transform", False):
            x = scalar_transform(x)
        return scalar_to_two_hot(x, self.cfg.model_support)

    def _value_target(self, z: np.ndarray) -> torch.Tensor:
        """Scale discounted returns with the SAME fixed scale as rewards.

        MCTS adds rewards and values directly. Scaling values by a moving batch
        stddev while scaling rewards by train_reward_scale made those quantities
        dimensionally incompatible. One fixed positive scale preserves the exact
        raw-unit objective after inference unscaling.
        """
        rs = max(float(getattr(self.cfg, "train_reward_scale", 1.0)), 1e-9)
        scaled = z * rs
        return self._scalar_target(torch.as_tensor(scaled, dtype=torch.float32))

    def _build_targets(self, batch: list, unroll: int):
        """Targets aligned to a K-step unroll (canonical MuZero conventions).

        Our game arrays are departure-indexed: rewards[i] is the reward
        *produced by* actions[i] (arriving at position i+1). Unroll step k
        consumes actions[t+k-1] and arrives at position t+k, so:
        - policy target = MCTS visits at position t+k
        - value target  = return-to-go at position t+k. With train_td_steps
          n>0 this is the canonical n-step bootstrap:
              z = r_idx + γ r_{idx+1} + ... + γ^{n-1} r_{idx+n-1}
                  + γ^n · v(root_{idx+n})
          (the stored root value is already raw-return units; rewards and
          values share one fixed train_reward_scale only inside the network)
        - reward target = rewards[t+k-1]  (the reward INTO position t+k)
        """
        td = self.cfg.train_td_steps
        gamma = self.cfg.env_gamma

        def value_target(g, idx: int) -> float:
            if idx >= len(g):
                return g.returns[-1]
            if not td:
                return g.returns[idx]
            z, disc, j = 0.0, 1.0, 0
            while idx + j < len(g) and j < td:
                z += disc * g.rewards[idx + j]
                disc *= gamma
                j += 1
            if idx + j < len(g):
                # root_values are raw environment units because both value and
                # reward inference are unscaled by the same fixed factor.
                z += disc * g.root_values[idx + j]
            return z

        rs = getattr(self.cfg, "train_reward_scale", 1.0)   # rewards are
        # trained in scaled units so typical bars span several support bins
        T_pol, T_val, T_rew, T_mask = [], [], [], []
        for k in range(unroll + 1):
            pols, zs, rews, mask = [], [], [], []
            for g, t, _w in batch:
                idx = t + k
                inb = idx < len(g)
                mask.append(1.0 if inb else 0.0)
                pols.append(g.policies[idx] if inb else g.policies[-1])
                zs.append(value_target(g, idx))
                ridx = idx - 1                      # reward INTO position idx
                rews.append(g.rewards[ridx] * rs if 0 <= ridx < len(g) else 0.0)
            T_pol.append(torch.as_tensor(np.stack(pols), dtype=torch.float32))
            T_val.append(self._value_target(np.array(zs)))
            T_rew.append(torch.as_tensor(np.array(rews), dtype=torch.float32))
            T_mask.append(torch.as_tensor(np.array(mask), dtype=torch.float32))
        return T_pol, T_val, T_rew, T_mask

    def train_step(self, buffer: ReplayBuffer) -> dict[str, float]:
        self.net.train()
        cfg = self.cfg
        device = next(self.net.parameters()).device
        batch = buffer.sample_batch(cfg.train_batch_size, cfg.train_unroll)
        obs0 = np.stack([g.obs[t] for g, t, _w in batch])
        obs0 = torch.as_tensor(obs0, dtype=torch.float32, device=device)
        # prioritized-replay IS weights, normalized to max 1 (uniform when
        # alpha=0: every weight is 1 and nothing changes)
        w_np = np.array([w for _g, _t, w in batch], dtype=np.float32)
        w_np /= max(w_np.max(), 1e-9)
        ws = torch.as_tensor(w_np, device=device)

        T_pol, T_val, T_rew, T_mask = self._build_targets(batch, cfg.train_unroll)
        T_pol = [t.to(device) for t in T_pol]
        T_val = [t.to(device) for t in T_val]
        T_rew = [t.to(device) for t in T_rew]
        T_mask = [t.to(device) for t in T_mask]

        # canonical weighting: step 0 counts 1.0; each unroll step counts 1/K
        step_w = [1.0] + [1.0 / cfg.train_unroll] * cfg.train_unroll
        use_cons = getattr(cfg, "train_consistency_w", 0.0) > 0
        stochastic = self.net.is_stochastic
        total = torch.zeros((), device=device)
        agg = {"policy": 0.0, "value": 0.0, "reward": 0.0, "consistency": 0.0}
        if stochastic:
            agg["afterstate_value"] = 0.0
            agg["chance"] = 0.0
            agg["chance_commitment"] = 0.0
        s = self.net.rep(obs0)
        for k in range(cfg.train_unroll + 1):
            obs_k = None
            if use_cons or (stochastic and k > 0):
                obs_k = torch.as_tensor(
                    np.stack([g.obs[t + k] if t + k < len(g) else g.obs[-1]
                              for g, t, _w in batch]),
                    dtype=torch.float32, device=device)
            if k > 0:
                # dynamics step with the action stored at t+k-1
                acts = torch.as_tensor([g.actions[t + k - 1] if t + k - 1 < len(g)
                                        else g.actions[-1] for g, t, _w in batch],
                                       device=device)
                onehot = F.one_hot(acts, self.net.n_actions).float()
                if stochastic:
                    af = self.net.after_dyn(s, onehot)
                    c_logits, af_v_logits = self.net.after_pred(af)
                    c_st, c_hard, c_probs = self.net.encode_chance(obs_k)
                    s, r_logits = self.net.stoch_dyn(af, c_st)
                    s.register_hook(lambda grad: grad * 0.5)
                    m_k = T_mask[k] * ws
                    msum_k = m_k.sum().clamp_min(1.0)
                    l_af_v = (-(T_val[k - 1] * F.log_softmax(af_v_logits, dim=-1)).sum(-1)
                              * m_k).sum() / msum_k
                    l_ch = (-(c_hard.detach() * F.log_softmax(c_logits, dim=-1)).sum(-1)
                            * m_k).sum() / msum_k
                    w_af_v = getattr(cfg, "train_w_afterstate_value", 0.5)
                    w_ch = getattr(cfg, "train_w_chance", 0.5)
                    w_div = getattr(cfg, "train_chance_entropy_w", 0.01)
                    l_div = torch.zeros((), device=device)
                    if w_div > 0.0 and self.net.chance_codes > 1:
                        p_bar = (c_probs * m_k.unsqueeze(-1)).sum(dim=0) / msum_k
                        ent = -(p_bar * torch.log(p_bar.clamp_min(1e-8))).sum()
                        l_div = (float(np.log(self.net.chance_codes)) - ent).clamp_min(0.0)
                    w_commit = getattr(cfg, "train_chance_commitment_w", 0.0)
                    l_commit = torch.zeros((), device=device)
                    if w_commit > 0.0:
                        c_emb = self.net.chance_embedding(obs_k)
                        l_commit = (((c_hard.detach() - c_emb) ** 2).mean(-1)
                                    * m_k).sum() / msum_k
                    total = total + step_w[k] * (
                        w_af_v * l_af_v + w_ch * l_ch + w_div * l_div
                        + w_commit * l_commit
                    )
                    agg["afterstate_value"] += float(l_af_v.detach()) / cfg.train_unroll
                    agg["chance"] += float(l_ch.detach()) / cfg.train_unroll
                    agg["chance_commitment"] += float(l_commit.detach()) / cfg.train_unroll
                else:
                    s, r_logits = self.net.dyn(s, onehot)
                    s.register_hook(lambda grad: grad * 0.5)  # MuZero appendix
            if use_cons:
                # EfficientZero temporal consistency: the unrolled latent at
                # step k should match (in projection space, stop-grad target)
                # the representation of the OBSERVATION at position t+k.
                with torch.no_grad():
                    target = self.net.consistency_target(self.net.rep(obs_k))
                    target = F.normalize(target, dim=-1)
                pred_c = F.normalize(self.net.consistency_predict(s), dim=-1)
                cos = (pred_c * target).sum(-1)
                m_c = T_mask[k] * ws
                lc = ((1.0 - cos) * m_c).sum() / m_c.sum().clamp_min(1.0)
                total = total + step_w[k] * cfg.train_consistency_w * lc
                agg["consistency"] += float(lc.detach()) / (cfg.train_unroll + 1)
            p_logits, v_logits = self.net.pred(s)
            m = T_mask[k] * ws                   # IS-corrected mask
            msum = m.sum().clamp_min(1.0)
            lp = (-(T_pol[k] * F.log_softmax(p_logits, dim=-1)).sum(-1) * m).sum() / msum
            lv = (-(T_val[k] * F.log_softmax(v_logits, dim=-1)).sum(-1) * m).sum() / msum
            total = total + step_w[k] * (cfg.train_w_policy * lp
                                         + cfg.train_w_value * lv)
            agg["policy"] += float(lp.detach()) / (cfg.train_unroll + 1)
            agg["value"] += float(lv.detach()) / (cfg.train_unroll + 1)
            if k > 0:
                r_target = self._scalar_target(T_rew[k])
                lr_ = (-(r_target * F.log_softmax(r_logits, dim=-1)).sum(-1)
                       * m).sum() / msum
                total = total + step_w[k] * cfg.train_w_reward * lr_
                agg["reward"] += float(lr_.detach()) / cfg.train_unroll

        # ---- action augmentation (DRQN-for-trading trick, MuZero form) ----
        # At the first unroll step the counterfactual reward of EVERY action
        # is exactly computable: same bar mu, same previous position, same
        # size scale -- only the target exposure changes. The reward head gets
        # n_actions x supervision per step instead of 1x, which is exactly the
        # fee/turnover structure the dynamics model most needs to learn.
        if getattr(cfg, "train_action_augment", 0.0) > 0.0:
            nA = self.net.n_actions
            s0 = self.net.rep(obs0)                     # root latents
            c1_hard = None
            if stochastic:
                obs1 = torch.as_tensor(
                    np.stack([g.obs[t + 1] if t + 1 < len(g) else g.obs[-1]
                              for g, t, _w in batch]),
                    dtype=torch.float32, device=device)
                with torch.no_grad():
                    _, c1_hard, _ = self.net.encode_chance(obs1)
            rows_t, rows_logits, rows_m = [], [], []
            for a in range(nA):
                onehot_a = torch.full((len(batch), nA), 0.0, device=device)
                onehot_a[:, a] = 1.0
                if stochastic:
                    af_a = self.net.after_dyn(s0, onehot_a)
                    _, r_logits_a = self.net.stoch_dyn(af_a, c1_hard)
                else:
                    _, r_logits_a = self.net.dyn(s0, onehot_a)
                tgt, mm_ = [], []
                for bi, (g, t, _w) in enumerate(batch):
                    cf_list = getattr(g, "cf_rewards", None)
                    has_cf = (t < len(g)) and (cf_list is not None) and len(cf_list) > t and len(cf_list[t]) == nA
                    ok_single = (t < len(g)) and len(g.mus) > t and len(g.scales) > t
                    if has_cf:
                        rw = float(cf_list[t][a])
                        tgt.append(rw * getattr(cfg, "train_reward_scale", 1.0))
                        mm_.append(T_mask[1][bi].item())
                    elif ok_single:
                        mu_bar = g.mus[t]
                        w_prev = float(g.obs[t][-1])
                        from .environment import action_to_position
                        w_new = action_to_position(a, nA, getattr(cfg, 'env_long_only', False)) * g.scales[t]
                        s_simple = float(np.expm1(mu_bar))
                        wealth = max(1.0 + w_new * s_simple, 1e-8)
                        cost_rate = cfg.env_fee_rate + getattr(cfg, "env_slippage_rate", 0.0)
                        rw = float(np.log(wealth)) - cost_rate * abs(w_new - w_prev)
                        tgt.append(rw * getattr(cfg, "train_reward_scale", 1.0))
                        mm_.append(T_mask[1][bi].item())
                    else:
                        tgt.append(0.0)
                        mm_.append(0.0)
                rows_t.append(torch.as_tensor(np.array(tgt), dtype=torch.float32))
                rows_logits.append(r_logits_a)
                rows_m.append(torch.as_tensor(np.array(mm_), dtype=torch.float32))
            la_total = torch.zeros((), device=device)
            for a in range(nA):
                tt = self._scalar_target(rows_t[a].to(device))
                mm2 = rows_m[a].to(device) * ws
                la = (-(tt * F.log_softmax(rows_logits[a], dim=-1)).sum(-1)
                      * mm2).sum() / mm2.sum().clamp_min(1.0)
                la_total = la_total + la
            la_total = la_total / nA
            total = total + cfg.train_action_augment * la_total
            agg["augment"] = float(la_total.detach())

        self.opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        self.opt.step()
        self.step_count += 1
        out = {
            "policy": agg["policy"], "value": agg["value"],
            "reward": agg["reward"], "consistency": agg["consistency"],
            "total": float(total.item()),
        }
        if stochastic:
            out["afterstate_value"] = agg["afterstate_value"]
            out["chance"] = agg["chance"]
            out["chance_commitment"] = agg["chance_commitment"]
        if "augment" in agg:
            out["augment"] = agg["augment"]
        return out

    def train_epochs(self, buffer: ReplayBuffer, epochs: int) -> dict[str, float]:
        agg: dict[str, float] = {}
        for _ in range(epochs):
            losses = self.train_step(buffer)
            for k, v in losses.items():
                agg[k] = agg.get(k, 0.0) + v / epochs
        return agg


# --------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, net: MuZeroNet, cfg: Config, scaler, extra: dict | None = None):
    payload = {
        "state_dict": net.state_dict(),
        "config": cfg.to_dict(),
        "scaler": scaler.state() if scaler else None,
        "obs_dim": net.obs_dim,
        "n_feat": net.n_feat,
        "n_actions": net.n_actions,
        "param_count": net.param_count(),
        "format_version": 2,  # unified raw-unit reward/value inference
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[MuZeroNet, Config, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format_version", 1) < 2:
        warnings.warn(
            "checkpoint uses pre-v2 mixed reward/value units and pre-Markov meta observations; "
            "retrain before research or paper-trading use",
            UserWarning,
            stacklevel=2,
        )
    cfg = Config.from_dict(payload["config"])
    n_feat = payload.get("n_feat")
    net = MuZeroNet(payload["obs_dim"], payload["n_actions"],
                    cfg.model_hidden, cfg.model_latent, cfg.model_support,
                    window=cfg.obs_window, n_feat=n_feat or 0,
                    tx_layers=cfg.model_tx_layers,
                    reward_scale=getattr(cfg, "train_reward_scale", 1.0),
                    chance_codes=getattr(cfg, "model_chance_codes", 0),
                    scalar_transform_enabled=getattr(cfg, "train_scalar_transform", False))
    net.load_state_dict(payload["state_dict"], strict=False)
    net.to(device).eval()
    return net, cfg, payload
