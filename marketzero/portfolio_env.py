"""Multi-asset equity portfolio environment with next-open execution and
realistic equity transaction & short-borrow costs.

Execution modes:
  - "next_open" (default for equities): the agent observes causal features at
    close[t], submits target weights after close[t], fills at open[t+1], and
    accrues the open[t+1] -> open[t+2] simple return. Disjoint open-to-open
    intervals telescope cleanly without dropping or double-counting overnight
    gaps and eliminate close-fill lookahead.
  - "close": decides at close[t] and accrues close[t] -> close[t+1].

Costs:
  - Proportional commission + spread/slippage on L1 portfolio turnover:
        fee = (fee_rate + slippage_rate) * sum_i |w_new[i] - w_prev[i]|
  - Daily short-borrow fee on gross short notional:
        borrow = (short_borrow_rate / bars_per_year) * sum_i max(0, -w_new[i])
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .environment import EpisodeStats
from .equities import EquityUniverse


def project_weights(weights: np.ndarray,
                    long_only: bool = False,
                    market_neutral: bool = False,
                    max_weight: float = 1.0,
                    max_gross_leverage: float = 1.0) -> np.ndarray:
    """Project raw target weights onto portfolio constraints.

    Guarantees:
      - Finite values (NaN/inf -> 0.0)
      - |w_i| <= max_weight
      - sum(|w_i|) <= max_gross_leverage
      - w_i >= 0 if long_only
      - sum(w_i) == 0 if market_neutral (and not long_only)
    """
    w = np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if max_weight <= 0.0 or max_gross_leverage <= 0.0:
        return np.zeros_like(w)

    if long_only:
        w = np.clip(w, 0.0, max_weight)
        s = float(w.sum())
        if s > max_gross_leverage:
            w = w * (max_gross_leverage / s)
        return w

    if market_neutral:
        if len(w) < 2:
            return np.zeros_like(w)
        centered = w - float(w.mean())
        pos = np.clip(centered, 0.0, max_weight)
        neg = np.clip(-centered, 0.0, max_weight)
        p_sum, n_sum = float(pos.sum()), float(neg.sum())
        if p_sum <= 1e-12 or n_sum <= 1e-12:
            return np.zeros_like(w)
        leg = min(p_sum, n_sum, 0.5 * max_gross_leverage)
        return pos * (leg / p_sum) - neg * (leg / n_sum)

    w = np.clip(w, -max_weight, max_weight)
    gross = float(np.abs(w).sum())
    if gross > max_gross_leverage:
        w = w * (max_gross_leverage / gross)
    return w


class PortfolioEnv:
    """Multi-asset portfolio replay environment for U.S. equities."""

    def __init__(
        self,
        features: np.ndarray,
        close_to_close_ret: np.ndarray,
        open_to_open_ret: np.ndarray | None = None,
        open_to_close_ret: np.ndarray | None = None,
        dates=None,
        symbols: list[str] | None = None,
        execution: str = "next_open",
        fee_rate: float = 0.0002,
        slippage_rate: float = 0.0005,
        short_borrow_rate: float = 0.01,
        bars_per_year: int = 252,
        rebalance_band: float = 0.0,
        obs_window: int = 0,
        long_only: bool = False,
        market_neutral: bool = False,
        max_weight: float = 1.0,
        max_gross_leverage: float = 1.0,
    ):
        if execution not in ("next_open", "close"):
            raise ValueError(f"unsupported execution mode {execution!r}")
        if execution == "next_open" and open_to_open_ret is None:
            raise ValueError("open_to_open_ret is required when execution='next_open'")

        self.feat = np.asarray(features, dtype=np.float32)
        if self.feat.ndim != 3:
            raise ValueError(f"features must have shape (T, N, F), got {self.feat.shape}")
        self.T, self.N, self.n_asset_feat = self.feat.shape
        self.c2c = np.asarray(close_to_close_ret, dtype=np.float64)
        self.o2o = (
            np.asarray(open_to_open_ret, dtype=np.float64)
            if open_to_open_ret is not None
            else None
        )
        if self.c2c.shape != (self.T, self.N):
            raise ValueError("close_to_close_ret shape mismatch")
        if self.o2o is not None and self.o2o.shape != (self.T, self.N):
            raise ValueError("open_to_open_ret shape mismatch")
        self.o2c = (
            np.asarray(open_to_close_ret, dtype=np.float64)
            if open_to_close_ret is not None else None
        )
        if self.o2c is not None and self.o2c.shape != (self.T, self.N):
            raise ValueError("open_to_close_ret shape mismatch")

        self.dates = dates
        self.symbols = list(symbols) if symbols is not None else [f"A{k}" for k in range(self.N)]
        self.execution = execution
        self.fee_rate = float(fee_rate)
        self.slippage_rate = float(slippage_rate)
        self.short_borrow_rate = float(short_borrow_rate)
        self.bars_per_year = max(1, int(bars_per_year))
        self.rebalance_band = max(0.0, float(rebalance_band))
        self.window = max(0, int(obs_window))
        self.long_only = bool(long_only)
        self.market_neutral = bool(market_neutral)
        self.max_weight = float(max_weight)
        self.max_gross_leverage = float(max_gross_leverage)

        self._ret_offset = 2 if execution == "next_open" else 1
        self._max_end = self.T - self._ret_offset
        if self._max_end < 2:
            raise ValueError("universe too short for execution mode")

        bar_dim = self.N * self.n_asset_feat
        self.n_features = (self.window * bar_dim + self.N) if self.window > 1 else (bar_dim + self.N)

        self.i = 0
        self._end = self._max_end
        self.w = np.zeros(self.N, dtype=np.float64)          # causal close-visible holdings
        self._w_hidden = np.zeros(self.N, dtype=np.float64)  # execution-time holdings
        self.stats = EpisodeStats()
        self._forced_flat = False

    def reset(self, start: int | None = None, rng: np.random.Generator | None = None,
              episode_len: int | None = None) -> np.ndarray:
        length = episode_len or (self._max_end - 1)
        if start is None:
            hi = max(1, self._max_end - length)
            start = int(rng.integers(1, hi)) if hi > 1 and rng is not None else 1
        if start < 0 or start >= self._max_end:
            raise ValueError(f"start={start} out of range [0, {self._max_end - 1}]")
        self.i = int(start)
        self._end = min(self.i + length, self._max_end)
        self.w = np.zeros(self.N, dtype=np.float64)
        self._w_hidden = np.zeros(self.N, dtype=np.float64)
        self.stats = EpisodeStats()
        self._forced_flat = False
        return self.obs()

    def force_flat(self) -> None:
        """Risk governor kill-switch: liquidate all positions and stay flat."""
        self._forced_flat = True

    def obs(self) -> np.ndarray:
        if self.window > 1:
            lo = max(0, self.i - self.window + 1)
            win = self.feat[lo:self.i + 1]
            pad = self.window - win.shape[0]
            if pad:
                win = np.concatenate(
                    [np.zeros((pad, self.N, self.n_asset_feat), dtype=np.float32), win],
                    axis=0,
                )
            return np.concatenate([win.reshape(-1), self.w.astype(np.float32)])
        return np.concatenate([self.feat[self.i].reshape(-1), self.w.astype(np.float32)])

    def step(self, target_weights: np.ndarray, size_scale: float = 1.0) -> tuple[np.ndarray, float, bool, dict]:
        """Rebalance to `target_weights * size_scale` and accrue one bar."""
        assert 0.0 <= size_scale <= 1.0
        if self._forced_flat:
            w_new = np.zeros(self.N, dtype=np.float64)
        else:
            raw = np.asarray(target_weights, dtype=np.float64)
            if raw.shape != (self.N,):
                raise ValueError(f"expected weights of shape ({self.N},), got {raw.shape}")
            w_proj = project_weights(
                raw,
                long_only=self.long_only,
                market_neutral=self.market_neutral,
                max_weight=self.max_weight,
                max_gross_leverage=self.max_gross_leverage,
            )
            w_new = w_proj * float(size_scale)

        # No-trade band: skip per-asset adjustments smaller than the band.
        # Closing trades (target exactly 0) are exempt -- risk reduction must
        # never be blocked by cost logic.
        if self.rebalance_band > 0.0 and not self._forced_flat:
            dev = np.abs(w_new - self._w_hidden)
            skip = (dev <= self.rebalance_band) & (w_new != 0.0)
            w_new = np.where(skip, self._w_hidden, w_new)

        ret_idx = self.i + self._ret_offset
        if ret_idx >= self.T:
            raise IndexError("step() past end of slice")

        ret_vec = self.o2o[ret_idx] if self.execution == "next_open" else self.c2c[ret_idx]
        turnover = float(np.abs(w_new - self._w_hidden).sum())
        fee = (self.fee_rate + self.slippage_rate) * turnover
        short_notional = float(np.maximum(0.0, -w_new).sum())
        borrow = (self.short_borrow_rate / self.bars_per_year) * short_notional

        simple_rets = np.expm1(ret_vec)
        port_simple = float(np.dot(w_new, simple_rets))
        wealth = max(1.0 + port_simple, 1e-8)
        reward = float(np.log(wealth)) - fee - borrow

        # Hidden execution-time holdings entering the next open rebalance use the
        # full open-to-open outcome. They are realistic for turnover accounting but
        # are NOT yet observable at the next close because they include the future
        # overnight move. The public causal holding state uses only the intraday
        # open-to-close move already known at that close.
        self._w_hidden = (w_new * (1.0 + simple_rets)) / wealth
        if self.execution == "next_open":
            if self.o2c is not None:
                intra = np.expm1(self.o2c[self.i + 1])
                intra_wealth = max(1.0 + float(np.dot(w_new, intra)), 1e-8)
                self.w = (w_new * (1.0 + intra)) / intra_wealth
            else:
                # Conservative causal fallback when only return arrays are supplied:
                # expose the executed target rather than future-drifted holdings.
                self.w = w_new.copy()
        else:
            self.w = self._w_hidden.copy()
        self.i += 1

        st = self.stats
        st.rewards.append(reward)
        st.equity *= float(np.exp(reward))
        st.peak = max(st.peak, st.equity)
        st.max_drawdown = max(st.max_drawdown, 1.0 - st.equity / st.peak)
        done = self.i >= self._end

        info = {
            "index": self.i,
            "ret_index": ret_idx,
            "date": self.dates[self.i] if self.dates is not None else self.i,
            "weights": w_new.copy(),
            "drifted_weights": self._w_hidden.copy(),
            "gross_leverage": float(np.abs(w_new).sum()),
            "net_exposure": float(w_new.sum()),
            "turnover": turnover,
            "fee": fee,
            "borrow": borrow,
            "reward": reward,
            "equity": st.equity,
            "daily_loss": max(0.0, -reward),
            "drawdown": 1.0 - st.equity / st.peak,
            "halted": self._forced_flat,
        }
        return self.obs(), reward, done, info


@dataclass
class PortfolioActionSpace:
    """Maps discrete MCTS action indices to causal portfolio weight templates.

    Actions (n_actions = 5):
      0: Cash (flat)
      1: Equal-weight long
      2: 20d cross-sectional momentum (long top half; short bottom half if allowed)
      3: 5d cross-sectional mean-reversion (contrarian)
      4: Inverse-volatility weighted long
    """
    feature_names: list[str]
    long_only: bool = False
    market_neutral: bool = False
    max_weight: float = 1.0
    max_gross_leverage: float = 1.0
    n_actions: int = field(default=5, init=False)

    def _idx(self, name: str) -> int:
        return self.feature_names.index(name)

    def action_to_weights(self, action: int, bar_features: np.ndarray) -> np.ndarray:
        """Convert discrete `action` and day-t features (N, F) into target weights."""
        if not (0 <= action < self.n_actions):
            raise ValueError(f"action {action} out of range [0, {self.n_actions - 1}]")
        N = bar_features.shape[0]
        if action == 0:
            return np.zeros(N, dtype=np.float64)
        if action == 1:
            raw = np.ones(N, dtype=np.float64) / N
        elif action == 2:
            scores = bar_features[:, self._idx("cs_ret20_z")].astype(np.float64)
            raw = self._rank_weights(scores)
        elif action == 3:
            scores = -bar_features[:, self._idx("cs_ret5_z")].astype(np.float64)
            raw = self._rank_weights(scores)
        else:
            # Monotone low-vol tilt: works for both raw vol20 and z-scored vol20
            vol = np.clip(bar_features[:, self._idx("vol20")].astype(np.float64), -5.0, 5.0)
            inv_vol = np.exp(-vol)
            raw = inv_vol / inv_vol.sum()
        return project_weights(
            raw,
            long_only=self.long_only,
            market_neutral=self.market_neutral,
            max_weight=self.max_weight,
            max_gross_leverage=self.max_gross_leverage,
        )

    def _rank_weights(self, scores: np.ndarray) -> np.ndarray:
        N = len(scores)
        order = np.argsort(scores)
        k = max(1, N // 2)
        w = np.zeros(N, dtype=np.float64)
        w[order[-k:]] = 1.0 / k
        if not self.long_only:
            w[order[:k]] = -1.0 / k
        return w


def equal_weight_buy_hold(universe: EquityUniverse, start: int, end: int,
                          execution: str = "next_open") -> np.ndarray:
    """Exact per-bar log-returns of a daily-rebalanced equal-weight benchmark."""
    if execution not in ("next_open", "close"):
        raise ValueError(f"unsupported execution mode {execution!r}")
    offset = 2 if execution == "next_open" else 1
    rets = universe.open_to_open_ret if execution == "next_open" else universe.close_to_close_ret
    sl = rets[start + offset:end + offset]
    simple = np.expm1(sl).mean(axis=1)
    return np.log(np.maximum(1.0 + simple, 1e-8))
