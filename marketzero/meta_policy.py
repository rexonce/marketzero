"""Fast causal contextual meta-policy baseline.

This module is deliberately simpler than Stochastic MuZero: it uses the exact
counterfactual one-step action rewards emitted by `MetaPortfolioEnv` under a
causal behavior policy, fits ridge action-value models on a training prefix,
and evaluates the greedy policy on later bars. It is a diagnostic lower-cost
benchmark for the harder model-based RL system, not a replacement validation
gate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .equities import EquityUniverse
from .meta_portfolio import MetaPortfolioEnv, PortfolioActionBook


@dataclass
class ContextualRidgePolicy:
    """Linear action-value model `Q(x, a) = x @ coef[:, a]`."""

    coef: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    n_bar_features: int
    n_actions: int

    def predict(self, x_raw: np.ndarray) -> np.ndarray:
        x = np.asarray(x_raw, dtype=np.float64).copy()
        x[: self.n_bar_features] = (
            x[: self.n_bar_features] - self.feature_mean
        ) / self.feature_scale
        x = np.concatenate([np.ones(1, dtype=np.float64), x])
        return x @ self.coef


def context_vector(
    meta_row: np.ndarray,
    last_action: int,
    holdings: np.ndarray,
    n_actions: int,
) -> np.ndarray:
    """Build the causal decision context visible before choosing an action."""
    meta_row = np.asarray(meta_row, dtype=np.float64)
    w = np.asarray(holdings, dtype=np.float64)
    stance = np.zeros(n_actions, dtype=np.float64)
    stance[int(last_action)] = 1.0
    gross = float(np.abs(w).sum())
    net = float(w.sum())
    max_abs = float(np.abs(w).max()) if w.size else 0.0
    return np.concatenate([
        meta_row,
        stance,
        w,
        np.array([gross, net, max_abs], dtype=np.float64),
    ])


def fixed_action_horizon_rewards(
    universe: EquityUniverse,
    book: PortfolioActionBook,
    global_t: int,
    w_prev: np.ndarray,
    *,
    horizon: int,
    execution: str,
    fee_rate: float,
    slippage_rate: float,
    short_borrow_rate: float,
    bars_per_year: int,
    rebalance_band: float,
) -> np.ndarray:
    """Exact H-bar log-reward of committing to each action from the current state.

    The first step includes the true turnover/borrow cost of moving from
    `w_prev`; later steps keep the same stance and therefore capture part of the
    delayed consequence that one-step contextual bandits ignore. Rewards are log
    returns, so their sum is the H-bar compounded value.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    offset = 2 if execution == "next_open" else 1
    ret_mat = universe.open_to_open_ret if execution == "next_open" else universe.close_to_close_ret
    cost_rate = float(fee_rate + slippage_rate)
    out = np.zeros(book.n_actions, dtype=np.float64)
    for action in range(book.n_actions):
        w = np.asarray(w_prev, dtype=np.float64).copy()
        total = 0.0
        for h in range(horizon):
            gt = int(global_t) + h
            ret_idx = gt + offset
            simple = np.expm1(ret_mat[ret_idx])
            target = book.weights_at(gt, action)
            if rebalance_band > 0.0:
                dev = np.abs(target - w)
                skip = (dev <= rebalance_band) & (target != 0.0)
                target = np.where(skip, w, target)
            turnover = float(np.abs(target - w).sum())
            fee = cost_rate * turnover
            short_notional = float(np.maximum(0.0, -target).sum())
            borrow = (float(short_borrow_rate) / max(1, bars_per_year)) * short_notional
            wealth = max(1.0 + float(np.dot(target, simple)), 1e-8)
            total += float(np.log(wealth)) - fee - borrow
            w = (target * (1.0 + simple)) / wealth
        out[action] = total
    return out



class ContextualHistGBPolicy:
    """Small nonlinear contextual action-value baseline.

    Gradient boosting can represent interactions/regime thresholds that linear
    ridge cannot. It is deliberately shallow and regularized; it remains an
    offline contextual-bandit approximation and is meaningful only through
    strictly forward evaluation.
    """

    def __init__(self, models, n_bar_features: int, n_actions: int):
        self.models = list(models)
        self.n_bar_features = int(n_bar_features)
        self.n_actions = int(n_actions)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).reshape(1, -1)
        return np.asarray([m.predict(x)[0] for m in self.models], dtype=np.float64)


def fit_contextual_histgb(
    rows: np.ndarray,
    cf_rewards: np.ndarray,
    *,
    n_bar_features: int,
    n_actions: int,
    max_iter: int = 120,
    learning_rate: float = 0.08,
    max_depth: int = 3,
    l2_regularization: float = 1.0,
    seed: int = 42,
) -> ContextualHistGBPolicy:
    """Fit one shallow histogram-gradient-boosting value model per action."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    X = np.asarray(rows, dtype=np.float64)
    Y = np.asarray(cf_rewards, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y) or len(X) < 20:
        raise ValueError("invalid contextual gradient-boosting training arrays")
    if Y.shape[1] != n_actions:
        raise ValueError("counterfactual reward width does not match action count")
    models = []
    for a in range(n_actions):
        m = HistGradientBoostingRegressor(
            max_iter=int(max_iter),
            learning_rate=float(learning_rate),
            max_depth=int(max_depth),
            l2_regularization=float(l2_regularization),
            random_state=int(seed) + a,
        )
        m.fit(X, Y[:, a])
        models.append(m)
    return ContextualHistGBPolicy(
        models=models,
        n_bar_features=n_bar_features,
        n_actions=n_actions,
    )

def collect_behavior_rows(
    meta_features: np.ndarray,
    universe: EquityUniverse,
    book: PortfolioActionBook,
    *,
    execution: str,
    fee_rate: float,
    slippage_rate: float,
    short_borrow_rate: float,
    bars_per_year: int,
    obs_window: int,
    rebalance_band: float,
    start: int,
    end: int,
    seed: int,
    random_action_prob: float = 0.20,
    value_horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect causal contexts and exact counterfactual rewards on `[start, end)`.

    The behavior policy mostly persists in its current stance and occasionally
    samples a uniformly random action. Persistence creates realistic low-turnover
    states; randomization still gives every action counterfactual support.
    """
    if end <= start + 2:
        raise ValueError("behavior collection window too short")
    burn = min(obs_window - 1, start) if obs_window > 1 else 0
    lo = start - burn
    env = MetaPortfolioEnv(
        meta_features[lo:end], universe, book,
        execution=execution,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        short_borrow_rate=short_borrow_rate,
        bars_per_year=bars_per_year,
        obs_window=obs_window,
        start_offset=lo,
        burn_in=burn,
        rebalance_band=rebalance_band,
    )
    n_steps = env._max_end - burn
    env.reset(start=burn, episode_len=n_steps)
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    cfs: list[np.ndarray] = []
    done = False
    ret_offset = 2 if execution == "next_open" else 1
    while not done:
        global_t = env.start_offset + env.i
        # Do not train on incomplete horizon outcomes at the end of the causal
        # prefix; those labels would either truncate the future or leak past `end`.
        if global_t + ret_offset + value_horizon - 1 >= end:
            break
        rows.append(context_vector(meta_features[global_t], env.last_action, env.w, book.n_actions))
        horizon_cf = fixed_action_horizon_rewards(
            universe, book, global_t, env._w_hidden,
            horizon=value_horizon,
            execution=execution,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
            short_borrow_rate=short_borrow_rate,
            bars_per_year=bars_per_year,
            rebalance_band=rebalance_band,
        )
        if rng.random() < random_action_prob:
            action = int(rng.integers(0, book.n_actions))
        else:
            action = int(env.last_action)
        _, _, done, info = env.step(action)
        if value_horizon == 1:
            # Guard the exact accounting contract: the analytic one-step rollout
            # must reproduce the environment's counterfactual rewards bit-for-bit.
            np.testing.assert_allclose(horizon_cf, info["cf_rewards"], atol=1e-12, rtol=1e-10)
        cfs.append(horizon_cf)
    return np.asarray(rows, dtype=np.float64), np.asarray(cfs, dtype=np.float64)


def fit_contextual_ridge(
    rows: np.ndarray,
    cf_rewards: np.ndarray,
    *,
    n_bar_features: int,
    n_actions: int,
    ridge_alpha: float = 100.0,
) -> ContextualRidgePolicy:
    """Fit one shared multivariate ridge model for all action values."""
    X = np.asarray(rows, dtype=np.float64)
    Y = np.asarray(cf_rewards, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y) or len(X) < 20:
        raise ValueError("invalid contextual ridge training arrays")
    if Y.shape[1] != n_actions:
        raise ValueError("counterfactual reward width does not match action count")
    mean = X[:, :n_bar_features].mean(axis=0)
    scale = X[:, :n_bar_features].std(axis=0)
    scale = np.maximum(scale, 1e-8)
    Xs = X.copy()
    Xs[:, :n_bar_features] = (Xs[:, :n_bar_features] - mean) / scale
    Xd = np.concatenate([np.ones((len(Xs), 1), dtype=np.float64), Xs], axis=1)
    a = Xd.T @ Xd + float(ridge_alpha) * np.eye(Xd.shape[1], dtype=np.float64)
    a[0, 0] -= float(ridge_alpha)  # do not penalize intercept
    b = Xd.T @ Y
    coef = np.linalg.solve(a, b)
    return ContextualRidgePolicy(
        coef=coef,
        feature_mean=mean,
        feature_scale=scale,
        n_bar_features=n_bar_features,
        n_actions=n_actions,
    )


def evaluate_contextual_policy(
    policy: ContextualRidgePolicy,
    meta_features: np.ndarray,
    universe: EquityUniverse,
    book: PortfolioActionBook,
    *,
    execution: str,
    fee_rate: float,
    slippage_rate: float,
    short_borrow_rate: float,
    bars_per_year: int,
    obs_window: int,
    rebalance_band: float,
    start: int,
    end: int,
) -> dict:
    """Evaluate greedy contextual action selection on `[start, end)`."""
    if end <= start + 2:
        raise ValueError("evaluation window too short")
    burn = min(obs_window - 1, start) if obs_window > 1 else 0
    lo = start - burn
    env = MetaPortfolioEnv(
        meta_features[lo:end], universe, book,
        execution=execution,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        short_borrow_rate=short_borrow_rate,
        bars_per_year=bars_per_year,
        obs_window=obs_window,
        start_offset=lo,
        burn_in=burn,
        rebalance_band=rebalance_band,
    )
    n_steps = env._max_end - burn
    env.reset(start=burn, episode_len=n_steps)
    rewards: list[float] = []
    actions: list[int] = []
    turnovers: list[float] = []
    done = False
    while not done:
        global_t = env.start_offset + env.i
        x = context_vector(meta_features[global_t], env.last_action, env.w, book.n_actions)
        action = int(np.argmax(policy.predict(x)))
        _, reward, done, info = env.step(action)
        rewards.append(float(reward))
        actions.append(action)
        turnovers.append(float(info["turnover"]))
    return {
        "rewards": np.asarray(rewards, dtype=np.float64),
        "actions": np.asarray(actions, dtype=np.int64),
        "turnovers": np.asarray(turnovers, dtype=np.float64),
    }
