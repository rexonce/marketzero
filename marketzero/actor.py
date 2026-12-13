"""Self-play actor: replays random windows of history with search-guided play."""
from __future__ import annotations

import numpy as np

from .buffer import Game
from .environment import TradingEnv
from .models import MuZeroNet
from .mcts import run_mcts, select_action
from .risk import RiskGovernor


def play_episode(env: TradingEnv, net: MuZeroNet, cfg, rng: np.random.Generator,
                 training: bool = True, episode_len: int | None = None) -> Game:
    """One episode = one trajectory through a fixed market window.

    The market's moves are history (the opponent's play); ours depend on the
    agent's own decisions -- that dependence is what the agent must learn.
    """
    length = episode_len or cfg.env_episode_len
    obs = env.reset(rng=rng, episode_len=length)
    game = Game()
    # train with the same vol-targeted sizing the agent is evaluated under --
    # otherwise the learned policy/values fit a reward structure (full-size
    # positions) that deployment never uses
    gov = RiskGovernor(cfg) if (training and cfg.risk_apply_vol_target) else None
    done = False
    while not done:
        result = run_mcts(net, obs, cfg, training=training)
        if training:
            # temperature schedule: explore early in the episode, then exploit
            tau = (cfg.mcts_temperature if len(game) < cfg.mcts_temp_explore_steps
                   else cfg.mcts_temp_late)
            action = select_action(result["policy"], tau, rng)
        else:
            action = result["action"]
        game.obs.append(obs.copy())
        game.policies.append(result["policy"].copy())
        game.root_values.append(result["root_value"])
        game.actions.append(action)
        scale = gov.position_scale(env.w) if gov is not None else 1.0
        obs, reward, done, _info = env.step(action, size_scale=scale)
        if gov is not None:
            gov.observe_asset_return(_info["mu"])
        game.rewards.append(reward)
        game.mus.append(float(_info["mu"]))
        game.scales.append(float(scale))
        if "cf_rewards" in _info:
            game.cf_rewards.append(np.asarray(_info["cf_rewards"], dtype=np.float64).copy())
    game.compute_returns(cfg.env_gamma)
    return game


def reanalyze_game(game: Game, net: MuZeroNet, cfg) -> None:
    """MuZero reanalysis: re-run search on a stored game's positions and
    replace its policy/value statistics with the *current* network's.

    The trajectory (obs, actions, rewards) is fixed; only the search
    statistics are refreshed -- old experience gets the latest, stronger
    teacher (MuZero paper, appendix: Reanalyse)."""
    for t in range(len(game)):
        res = run_mcts(net, game.obs[t], cfg, training=False)
        game.policies[t] = res["policy"]
        game.root_values[t] = res["root_value"]
