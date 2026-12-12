"""PUCT Monte-Carlo Tree Search over the learned model.

Each simulation: select children maximizing
    Q(s,a) + c_puct * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a))
expand the first-reached leaf via g, evaluate it with f, and back up
(reward + discounted value) along the path. Root priors get Dirichlet
noise during training for exploration. The improved policy is the root
visit distribution -- search output is the network's teacher.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .models import MuZeroNet


class Node:
    __slots__ = ("prior", "visit_count", "value_sum", "reward", "children",
                 "hidden", "expanded", "depth", "is_chance")

    def __init__(self, prior: float = 0.0, is_chance: bool = False):
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.reward = 0.0            # predicted reward on the edge INTO this node
        self.children: dict[int, Node] = {}
        self.hidden: Optional[torch.Tensor] = None
        self.expanded = False
        self.depth = 0               # market-bar plies below the root
        self.is_chance = is_chance   # True for Stochastic MuZero afterstate/chance nodes

    def q(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count else 0.0

    def expand(self, priors: np.ndarray, children_are_chance: bool = False):
        self.expanded = True
        self.children = {
            a: Node(float(priors[a]), is_chance=children_are_chance)
            for a in range(len(priors))
        }
        # decision -> chance stays on the same bar; chance/decision -> decision advances 1 bar
        next_depth = self.depth if children_are_chance else self.depth + 1
        for ch in self.children.values():
            ch.depth = next_depth


class MinMaxStats:
    """Tracks the min/max of backed-up values across the tree so PUCT compares
    Q values on a normalized [0,1] scale (MuZero paper, appendix)."""

    def __init__(self):
        self.maximum = -float("inf")
        self.minimum = float("inf")

    def update(self, value: float) -> None:
        self.maximum = max(self.maximum, value)
        self.minimum = min(self.minimum, value)

    def normalize(self, value: float) -> float:
        if self.maximum > self.minimum:
            return (value - self.minimum) / (self.maximum - self.minimum)
        return value


def _puct(child: Node, parent_visits: int, c_puct: float, mm: MinMaxStats) -> float:
    u = c_puct * child.prior * math.sqrt(parent_visits) / (1.0 + child.visit_count)
    return mm.normalize(child.q()) + u


def backpropagate(path: list[Node], value: float, gamma: float,
                  mm: MinMaxStats | None = None) -> None:
    """Each node accumulates the discounted rewards below it plus leaf value.

    For Stochastic MuZero chance/afterstate nodes (`node.is_chance`), the edge
    from parent decision node into the afterstate elapses zero market bars, so
    no discount or reward is applied across that edge.
    """
    for node in reversed(path):
        node.value_sum += value
        node.visit_count += 1
        if mm is not None:
            mm.update(node.q())
        if not node.is_chance:
            value = node.reward + gamma * value


def run_mcts(net: MuZeroNet, obs: np.ndarray, cfg, training: bool = True,
             sims: int | None = None) -> dict:
    """Run a search from a raw observation. Returns action, improved policy,
    root value and the root node (for analysis / acting)."""
    net.eval()
    device = next(net.parameters()).device
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    n_sims = sims or (cfg.mcts_sims if training else cfg.mcts_eval_sims)

    stochastic = getattr(net, "is_stochastic", False)

    with torch.no_grad():
        p_logits, root_value, _, root_hidden = net.initial_inference(obs_t)
        root = Node(is_chance=False)
        root.hidden = root_hidden[0]
        root.expand(
            torch.softmax(p_logits, dim=-1)[0].cpu().numpy(),
            children_are_chance=stochastic,
        )
        if training and cfg.mcts_dirichlet_epsilon > 0:
            noise = np.random.dirichlet([cfg.mcts_dirichlet_alpha] * net.n_actions)
            eps = cfg.mcts_dirichlet_epsilon
            for a, node in root.children.items():
                node.prior = (1 - eps) * node.prior + eps * noise[a]

        mm = MinMaxStats()
        max_depth = cfg.mcts_max_depth or 0
        leaf_batch = max(1, getattr(cfg, "mcts_leaf_batch", 1))
        sims_done = 0
        while sims_done < n_sims:
            wave_n = min(leaf_batch, n_sims - sims_done)
            pend: dict[int, int] = {}              # virtual-loss visit counts
            todo_eval, todo_leaf = [], []          # (path, leaf, edge_idx) / (path, value)

            def _score(node: Node, a: int) -> float:
                ch = node.children[a]
                en = ch.visit_count + pend.get(id(ch), 0)
                if node.is_chance:
                    # Chance node: match visit share to learned outcome prior P(c|af)
                    return ch.prior / (1.0 + en)
                pv = node.visit_count + sum(
                    pend.get(id(c), 0) for c in node.children.values())
                u = cfg.mcts_c_puct * ch.prior * math.sqrt(pv) / (1.0 + en)
                return mm.normalize(ch.q()) + u

            # -- wave selection: collect leaf_batch leaves (virtual loss forces
            #    distinct picks since real stats only update after the wave)
            for _ in range(wave_n):
                node, path, new_node = root, [root], None
                while node.expanded and (max_depth <= 0 or node.depth < max_depth):
                    a = max(node.children, key=lambda k: _score(node, k))
                    child = node.children[a]
                    path.append(child)
                    if not child.expanded:
                        new_node = child
                        break
                    node = child
                if new_node is not None:
                    for n in path[1:]:
                        pend[id(n)] = pend.get(id(n), 0) + 1
                    parent = path[-2]
                    a = [k for k, v in parent.children.items() if v is new_node][0]
                    todo_eval.append((path, new_node, a))
                else:
                    # depth-capped node: bootstrap its Q without a net call
                    leaf = path[-1]
                    for n in path[1:]:
                        pend[id(n)] = pend.get(id(n), 0) + 1
                    todo_leaf.append((path, leaf.q()))
            sims_done += wave_n

            # -- batched expansion
            if todo_eval:
                if not stochastic:
                    states = torch.stack([p[-2].hidden for p, _, _ in todo_eval])
                    acts = torch.as_tensor([a for _, _, a in todo_eval],
                                           dtype=torch.long, device=device)
                    p_l, v, r, s_next = net.recurrent_inference(states, acts)
                    prios = torch.softmax(p_l, dim=-1).cpu().numpy()
                    for j, (path, leaf, _a) in enumerate(todo_eval):
                        leaf.hidden = s_next[j]
                        leaf.reward = float(r[j])
                        leaf.expand(prios[j])
                        backpropagate(path, float(v[j]), cfg.env_gamma, mm)
                else:
                    todo_after = [item for item in todo_eval if item[1].is_chance]
                    todo_chance = [item for item in todo_eval if not item[1].is_chance]
                    if todo_after:
                        states = torch.stack([p[-2].hidden for p, _, _ in todo_after])
                        acts = torch.as_tensor([a for _, _, a in todo_after],
                                               dtype=torch.long, device=device)
                        c_l, af_v, af = net.afterstate_inference(states, acts)
                        c_prios = torch.softmax(c_l, dim=-1).cpu().numpy()
                        for j, (path, leaf, _a) in enumerate(todo_after):
                            leaf.hidden = af[j]
                            leaf.reward = 0.0
                            leaf.expand(c_prios[j], children_are_chance=False)
                            backpropagate(path, float(af_v[j]), cfg.env_gamma, mm)
                    if todo_chance:
                        afs = torch.stack([p[-2].hidden for p, _, _ in todo_chance])
                        codes = torch.as_tensor([c for _, _, c in todo_chance],
                                                dtype=torch.long, device=device)
                        p_l, v, r, s_next = net.chance_inference(afs, codes)
                        prios = torch.softmax(p_l, dim=-1).cpu().numpy()
                        for j, (path, leaf, _c) in enumerate(todo_chance):
                            leaf.hidden = s_next[j]
                            leaf.reward = float(r[j])
                            leaf.expand(prios[j], children_are_chance=True)
                            backpropagate(path, float(v[j]), cfg.env_gamma, mm)
            for path, value in todo_leaf:
                backpropagate(path, value, cfg.env_gamma, mm)

    visits = np.array([root.children[a].visit_count for a in range(net.n_actions)], dtype=np.float64)
    policy = visits / visits.sum()
    return {
        "action": int(visits.argmax()),
        "policy": policy,
        "root_value": float(root.q()),
        "visits": visits,
        "root": root,
    }


def select_action(policy: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Temperature sampling from the visit distribution; tau->0 is greedy."""
    if temperature <= 1e-3:
        return int(policy.argmax())
    probs = policy ** (1.0 / temperature)
    probs = probs / probs.sum()
    return int(rng.choice(len(probs), p=probs))
