"""Level-2 Hierarchical Meta-Portfolio Stochastic MuZero Environment.

Bridges all three MarketZero pillars into one unified, leak-free system:
  - Level 1 (Phase 3 AlphaPool): discovers diverse, strictly causal
    cross-sectional stock-selection factors across N U.S. equities.
  - Level 2 (Phase 2 Stochastic MuZero): plans dynamically over a structured
    discrete Meta-Portfolio Action Book using a Transformer world model with
    exogenous discrete chance codes (learned market surprise regimes), MCTS
    lookahead, and exact multi-stock counterfactual reward augmentation.
  - Execution (Phase 1 PortfolioEnv): next-open fills, drifted holdings, L1
    turnover commission + slippage, and daily short-borrow costs.

Causality contract:
  - Every row `t` of `meta_features` and `action_book.weights` uses ONLY data
    known at or before `close[t]`.
  - Sleeve realized-health features at row `t` evaluate weights decided at
    `t - ret_offset` on returns already realized at or before `t` (zero peek).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alpha_search import AlphaPool, extract_base_panels, signal_to_weights
from .environment import EpisodeStats
from .equities import EquityUniverse
from .portfolio_env import project_weights


ACTION_NAMES_FULL: tuple[str, ...] = (
    "CASH",
    "DEFENSIVE_HEDGE",
    "LS_CONSERVATIVE",
    "LS_FULL",
    "DEFENSIVE_LOWVOL",
    "LONG_ALPHA_HALF",
    "LONG_ALPHA_FULL",
    "ACTIVE_130_30",
    "MARKET_BETA",
)

ACTION_NAMES_LONG_ONLY: tuple[str, ...] = (
    "CASH",
    "DEFENSIVE_LOWVOL",
    "LONG_ALPHA_HALF",
    "LONG_ALPHA_FULL",
    "MARKET_BETA",
)


def _clean(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _rolling_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    return _clean(pd.Series(x).rolling(w, min_periods=1).mean().to_numpy(dtype=np.float64))


def _rolling_std_1d(x: np.ndarray, w: int) -> np.ndarray:
    return _clean(pd.Series(x).rolling(w, min_periods=2).std(ddof=0).to_numpy(dtype=np.float64))


def _rolling_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    return _clean(pd.Series(x).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float64))


def _rolling_skew_1d(x: np.ndarray, w: int) -> np.ndarray:
    out = _clean(pd.Series(x).rolling(w, min_periods=4).skew().to_numpy(dtype=np.float64))
    return np.clip(out, -5.0, 5.0)


@dataclass
class PortfolioActionBook:
    """Precomputed strictly causal (K, T, N) target-weight tensor for K meta-actions."""
    action_names: tuple[str, ...]
    weights: np.ndarray          # (K, T, N) float64, already projected to constraints
    long_only: bool

    @property
    def n_actions(self) -> int:
        return len(self.action_names)

    def weights_at(self, t: int, action: int) -> np.ndarray:
        return self.weights[action, t]


def build_action_book(
    universe: EquityUniverse,
    pool: AlphaPool,
    *,
    long_only: bool = False,
    max_weight: float = 0.25,
    max_gross_leverage: float = 1.0,
    smooth_span: float = 3.0,
    bars_per_day: int = 1,
) -> PortfolioActionBook:
    """Build strictly causal target-weight books for each discrete meta-action.

    `smooth_span` is the EMA span (in bars) applied to the composite alpha signal
    before weight construction. Higher-frequency bars need proportionally longer
    spans to keep sleeve turnover survivable under that market's cost model:
    daily equities ~3, 4h crypto ~12-18 (2-3 days), 1h crypto ~36-72.

    `bars_per_day` scales trading-day-based windows (e.g. the 20-day low-vol
    window) so they measure the same economic horizon at any bar frequency.
    """
    T, N = universe.n_bars, universe.n_assets
    panels = extract_base_panels(universe)
    comp = pool.composite_signal(panels)          # (T, N), strictly causal

    # Smooth composite signal to damp single-bar microstructure churn; the span
    # must reflect the cost-of-turnover at this bar frequency, not the clock.
    comp_smooth = pd.DataFrame(comp).ewm(span=smooth_span, adjust=False).mean().to_numpy(dtype=np.float64)

    # 1) Cross-sectional alpha sleeves
    w_ls_raw = signal_to_weights(comp_smooth, long_only=False)
    w_lo_raw = signal_to_weights(comp_smooth, long_only=True)

    # 2) Defensive low-volatility book: inverse realized vol (strictly causal).
    # Window is scaled to ~20 trading days regardless of bar frequency:
    # daily equities use 20 bars, 4h crypto (6 bars/day) uses 120.
    vol_window = max(5, int(round(20 * max(1, bars_per_day))))
    vol20 = pd.DataFrame(universe.close_to_close_ret).rolling(
        vol_window, min_periods=3
    ).std(ddof=0).to_numpy(dtype=np.float64)
    vol20 = np.where(np.isfinite(vol20) & (vol20 > 1e-4), vol20, 0.02)
    inv_vol = 1.0 / vol20
    inv_vol = inv_vol / np.maximum(inv_vol.sum(axis=1, keepdims=True), 1e-12)

    # 3) Equal-weight market beta book
    w_eq = np.full((T, N), 1.0 / max(N, 1), dtype=np.float64)

    def _proj_series(raw: np.ndarray, *, lo: bool, mn: bool, gross: float) -> np.ndarray:
        out = np.zeros((T, N), dtype=np.float64)
        cap_gross = min(gross, max_gross_leverage)
        for t in range(T):
            out[t] = project_weights(
                raw[t],
                long_only=lo,
                market_neutral=mn,
                max_weight=max_weight,
                max_gross_leverage=cap_gross,
            )
        return out

    w_cash = np.zeros((T, N), dtype=np.float64)
    w_lo_full = _proj_series(w_lo_raw, lo=True, mn=False, gross=1.0)
    w_lo_half = 0.5 * w_lo_full
    w_beta = _proj_series(w_eq, lo=True, mn=False, gross=1.0)

    if long_only:
        w_def = _proj_series(inv_vol, lo=True, mn=False, gross=0.60)
        stacked = np.stack([w_cash, w_def, w_lo_half, w_lo_full, w_beta], axis=0)
        return PortfolioActionBook(
            action_names=ACTION_NAMES_LONG_ONLY,
            weights=stacked,
            long_only=True,
        )

    w_ls_full = _proj_series(w_ls_raw, lo=False, mn=True, gross=1.0)
    w_ls_half = 0.5 * w_ls_full
    w_def = _proj_series(inv_vol, lo=True, mn=False, gross=0.75)
    # 130/30 active extension (scaled within max_gross_leverage)
    w_130_30 = _proj_series(0.65 * w_eq + 0.35 * w_ls_full, lo=False, mn=False, gross=1.0)
    # Defensive market hedge: -50% beta + 50% L/S alpha
    w_hedge = _proj_series(-0.50 * w_eq + 0.50 * w_ls_full, lo=False, mn=False, gross=1.0)

    stacked = np.stack(
        [w_cash, w_hedge, w_ls_half, w_ls_full, w_def,
         w_lo_half, w_lo_full, w_130_30, w_beta],
        axis=0,
    )
    return PortfolioActionBook(
        action_names=ACTION_NAMES_FULL,
        weights=stacked,
        long_only=False,
    )


def _realized_sleeve_returns(
    weights: np.ndarray,
    universe: EquityUniverse,
    execution: str = "next_open",
) -> np.ndarray:
    """Strictly causal realized per-bar sleeve log-return known at close[t].

    In next_open mode: `open_to_open_ret[t]` (known at open[t] <= close[t]) was
    earned by weights decided at close[t-2].
    In close mode: `close_to_close_ret[t]` (known at close[t]) was earned by
    weights decided at close[t-1].
    """
    T = universe.n_bars
    offset = 2 if execution == "next_open" else 1
    ret_src = universe.open_to_open_ret if execution == "next_open" else universe.close_to_close_ret
    out = np.zeros(T, dtype=np.float64)
    if T > offset:
        s = np.expm1(ret_src[offset:])
        port = (weights[:-offset] * s).sum(axis=1)
        out[offset:] = np.log(np.maximum(1.0 + port, 1e-8))
    return _clean(out)


def compute_meta_features(
    universe: EquityUniverse,
    book: PortfolioActionBook,
    execution: str = "next_open",
) -> tuple[np.ndarray, list[str]]:
    """Compute strictly causal (T, F_meta) macro + cross-sectional + sleeve-health features."""
    T, N = universe.n_bars, universe.n_assets
    c2c = _clean(universe.close_to_close_ret)
    panels = extract_base_panels(universe)
    active = universe.active.astype(bool) if universe.active is not None else np.ones_like(c2c, dtype=bool)
    active_count = np.maximum(active.sum(axis=1), 1)

    def _masked_row_mean(x: np.ndarray) -> np.ndarray:
        return (np.where(active, x, 0.0).sum(axis=1) / active_count).astype(np.float64)

    # 1) Market regime features (point-in-time equal-weight universe index)
    mkt_r = _masked_row_mean(c2c)
    mkt_ret_5 = _rolling_sum_1d(mkt_r, 5)
    mkt_ret_20 = _rolling_sum_1d(mkt_r, 20)
    mkt_ret_60 = _rolling_sum_1d(mkt_r, 60)
    mkt_vol_5 = _rolling_std_1d(mkt_r, 5)
    mkt_vol_20 = _rolling_std_1d(mkt_r, 20)
    mkt_vol_60 = _rolling_std_1d(mkt_r, 60)
    mkt_vol_ratio = np.clip(mkt_vol_5 / np.maximum(mkt_vol_20, 1e-4), 0.0, 5.0)
    mkt_eq = np.exp(np.cumsum(mkt_r))
    mkt_peak60 = pd.Series(mkt_eq).rolling(60, min_periods=1).max().to_numpy(dtype=np.float64)
    mkt_dd_60 = _clean(1.0 - mkt_eq / np.maximum(mkt_peak60, 1e-12))
    mkt_skew_20 = _rolling_skew_1d(mkt_r, 20)

    # 2) Cross-sectional market structure (dispersion, breadth, correlation stress)
    xc = np.where(active, c2c - mkt_r[:, None], 0.0)
    cs_disp_1 = np.sqrt((xc ** 2).sum(axis=1) / active_count)
    cs_disp_20 = _rolling_mean_1d(cs_disp_1, 20)
    cs_breadth_20 = ((panels["ret20"] > 0.0) & active).sum(axis=1) / active_count - 0.5
    ret60 = np.zeros((T, N), dtype=np.float64)
    if T > 60:
        ret60[60:] = np.log(np.maximum(universe.close[60:], 1e-12) / np.maximum(universe.close[:-60], 1e-12))
    cs_breadth_60 = ((ret60 > 0.0) & active).sum(axis=1) / active_count - 0.5

    # Average rolling 20d stock-to-market correlation (spikes toward 1 in crashes)
    mkt_s = pd.Series(mkt_r)
    c2c_for_corr = pd.DataFrame(np.where(active, c2c, np.nan))
    corr_df = c2c_for_corr.rolling(20, min_periods=5).corr(mkt_s)
    corr_masked = np.where(active, corr_df.to_numpy(dtype=np.float64), np.nan)
    cs_avg_corr_20 = _clean(pd.DataFrame(corr_masked).mean(axis=1, skipna=True).to_numpy(dtype=np.float64))
    cs_parkinson = _masked_row_mean(panels["parkinson_vol"])
    cs_overnight = _masked_row_mean(panels["gap"])
    cs_amihud = _masked_row_mean(panels["amihud"])

    # 3) Strictly causal realized sleeve health (lagged by execution offset!)
    name_to_idx = {name: i for i, name in enumerate(book.action_names)}
    lo_idx = name_to_idx["LONG_ALPHA_FULL"]
    def_idx = name_to_idx["DEFENSIVE_LOWVOL"]
    lo_r = _realized_sleeve_returns(book.weights[lo_idx], universe, execution=execution)
    def_r = _realized_sleeve_returns(book.weights[def_idx], universe, execution=execution)

    cols = [
        mkt_r, mkt_ret_5, mkt_ret_20, mkt_ret_60,
        mkt_vol_5, mkt_vol_20, mkt_vol_60, mkt_vol_ratio, mkt_dd_60, mkt_skew_20,
        cs_disp_1, cs_disp_20, cs_breadth_20, cs_breadth_60,
        cs_avg_corr_20, cs_parkinson, cs_overnight, cs_amihud,
        _rolling_sum_1d(lo_r, 10), _rolling_sum_1d(lo_r, 40),
        _rolling_sum_1d(def_r, 10), _rolling_sum_1d(def_r, 40),
    ]
    names = [
        "mkt_ret_1d", "mkt_ret_5d", "mkt_ret_20d", "mkt_ret_60d",
        "mkt_vol_5d", "mkt_vol_20d", "mkt_vol_60d", "mkt_vol_ratio", "mkt_dd_60d", "mkt_skew_20d",
        "cs_disp_1d", "cs_disp_20d", "cs_breadth_20d", "cs_breadth_60d",
        "cs_avg_corr_20d", "cs_parkinson", "cs_overnight", "cs_amihud",
        "lo_alpha_ret_10d", "lo_alpha_ret_40d",
        "def_lowvol_ret_10d", "def_lowvol_ret_40d",
    ]

    if "LS_FULL" in name_to_idx:
        ls_r = _realized_sleeve_returns(book.weights[name_to_idx["LS_FULL"]], universe, execution=execution)
        ls_vol = np.maximum(_rolling_std_1d(ls_r, 20), 1e-4)
        ls_sr20 = np.clip(_rolling_mean_1d(ls_r, 20) / ls_vol, -5.0, 5.0)
        cols.extend([_rolling_sum_1d(ls_r, 10), _rolling_sum_1d(ls_r, 40), ls_sr20])
        names.extend(["ls_alpha_ret_10d", "ls_alpha_ret_40d", "ls_alpha_sr_20d"])

    mat = np.column_stack(cols).astype(np.float32)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, names


class MetaPortfolioEnv:
    """Discrete-action multi-stock equity portfolio environment for Stochastic MuZero.

    Matches `TradingEnv`'s interface (`reset`, `step`, `obs`, `force_flat`,
    `n_features`, `n_actions`) while simulating realistic N-stock rebalancing,
    next-open execution, drifted holdings, L1 turnover costs, short-borrow fees,
    and exact per-step counterfactual rewards for ALL K actions.
    """

    def __init__(
        self,
        meta_features: np.ndarray,
        universe: EquityUniverse,
        action_book: PortfolioActionBook,
        *,
        execution: str = "next_open",
        fee_rate: float = 0.0002,
        slippage_rate: float = 0.0005,
        short_borrow_rate: float = 0.01,
        bars_per_year: int = 252,
        obs_window: int = 20,
        start_offset: int = 0,
        burn_in: int = 0,
        rebalance_band: float = 0.0,
    ):
        self.feat = np.asarray(meta_features, dtype=np.float32)
        self.universe = universe
        self.book = action_book
        self.execution = execution
        self.fee_rate = float(fee_rate)
        self.slippage_rate = float(slippage_rate)
        self.short_borrow_rate = float(short_borrow_rate)
        self.bars_per_year = max(1, int(bars_per_year))
        self.window = max(0, int(obs_window))
        self.start_offset = int(start_offset)
        self.burn_in = max(0, int(burn_in))
        self.rebalance_band = max(0.0, float(rebalance_band))

        self.T = int(self.feat.shape[0])
        self.N = universe.n_assets
        self.n_bar_feat = int(self.feat.shape[1])
        self.n_actions = action_book.n_actions
        # Markov state = causal market/sleeve window + current stance + actual
        # drifted asset holdings. Omitting holdings made the same observation map
        # to different transition/reward distributions because turnover cost and
        # next-bar exposure depend on the portfolio vector.
        self.n_features = (
            (self.window * self.n_bar_feat + 1 + self.N)
            if self.window > 1 else (self.n_bar_feat + 1 + self.N)
        )

        self._ret_offset = 2 if execution == "next_open" else 1
        self._ret_mat = (
            universe.open_to_open_ret if execution == "next_open" else universe.close_to_close_ret
        )
        self._mkt_mu = universe.close_to_close_ret.mean(axis=1)
        self._max_end = self.T - self._ret_offset
        if self._max_end < 2:
            raise ValueError("meta portfolio slice too short")

        self.i = 0
        self._end = self._max_end
        self.w = np.zeros(self.N, dtype=np.float64)          # causal close-visible holdings
        self._w_hidden = np.zeros(self.N, dtype=np.float64)  # execution-time holdings
        self.last_action = 0
        self.stats = EpisodeStats()
        self._forced_flat = False

    def _stance_scalar(self) -> float:
        """Unique normalized stance code in [-1, 1] identifying current portfolio action."""
        if self.n_actions <= 1:
            return 0.0
        return float(2.0 * self.last_action / (self.n_actions - 1) - 1.0)

    def reset(
        self,
        start: int | None = None,
        episode_len: int = 252,
        rng: np.random.Generator | None = None,
        min_start: int | None = None,
    ) -> np.ndarray:
        ms = self.burn_in if min_start is None else max(0, int(min_start))
        max_start = max(ms, self._max_end - episode_len)
        if start is None:
            if rng is not None and max_start > ms:
                start = int(rng.integers(ms, max_start + 1))
            else:
                start = ms
        self.i = int(np.clip(start, 0, self._max_end - 1))
        self._end = min(self.i + episode_len, self._max_end)
        self.w = np.zeros(self.N, dtype=np.float64)
        self._w_hidden = np.zeros(self.N, dtype=np.float64)
        self.last_action = 0
        self.stats = EpisodeStats()
        self._forced_flat = False
        return self.obs()

    def force_flat(self) -> None:
        self._forced_flat = True

    def obs(self) -> np.ndarray:
        sc = self._stance_scalar()
        if self.window > 1:
            lo = max(0, self.i - self.window + 1)
            win = self.feat[lo:self.i + 1]
            pad = self.window - win.shape[0]
            if pad > 0:
                win = np.vstack([np.zeros((pad, self.n_bar_feat), dtype=np.float32), win])
            return np.concatenate([
                win.reshape(-1),
                np.array([sc], dtype=np.float32),
                self.w.astype(np.float32),
            ])
        return np.concatenate([
            self.feat[self.i],
            np.array([sc], dtype=np.float32),
            self.w.astype(np.float32),
        ])

    def _eval_action_reward(
        self,
        global_t: int,
        action: int,
        w_prev: np.ndarray,
        simple_rets: np.ndarray,
        size_scale: float,
    ) -> tuple[float, np.ndarray, float, float, float, np.ndarray]:
        """Exact multi-stock portfolio step for a candidate action."""
        w_target = self.book.weights_at(global_t, action) * float(size_scale)
        # No-trade band (identical semantics to PortfolioEnv): skip small
        # per-asset adjustments; closing trades (target exactly 0) exempt.
        if self.rebalance_band > 0.0:
            dev = np.abs(w_target - w_prev)
            skip = (dev <= self.rebalance_band) & (w_target != 0.0)
            w_target = np.where(skip, w_prev, w_target)
        turnover = float(np.abs(w_target - w_prev).sum())
        fee = (self.fee_rate + self.slippage_rate) * turnover
        short_notional = float(np.maximum(0.0, -w_target).sum())
        borrow = (self.short_borrow_rate / self.bars_per_year) * short_notional
        port_simple = float(np.dot(w_target, simple_rets))
        wealth = max(1.0 + port_simple, 1e-8)
        reward = float(np.log(wealth)) - fee - borrow
        w_drifted = (w_target * (1.0 + simple_rets)) / wealth
        return reward, w_drifted, turnover, fee, borrow, w_target

    def step(self, action: int, size_scale: float = 1.0) -> tuple[np.ndarray, float, bool, dict]:
        assert 0 <= action < self.n_actions
        assert 0.0 <= size_scale <= 1.0
        eff_action = 0 if self._forced_flat else int(action)
        eff_scale = 0.0 if self._forced_flat else float(size_scale)

        global_t = self.start_offset + self.i
        ret_idx = global_t + self._ret_offset
        if ret_idx >= self.universe.n_bars:
            raise IndexError("MetaPortfolioEnv.step() past end of universe")

        ret_vec = self._ret_mat[ret_idx]
        simple_rets = np.expm1(ret_vec)
        w_prev = self._w_hidden

        # Exact counterfactual rewards for ALL K actions (for Stochastic MuZero augmentation!)
        cf_rewards = np.empty(self.n_actions, dtype=np.float64)
        chosen_out = None
        for a in range(self.n_actions):
            res_a = self._eval_action_reward(global_t, a, w_prev, simple_rets, eff_scale)
            cf_rewards[a] = res_a[0]
            if a == eff_action:
                chosen_out = res_a

        assert chosen_out is not None
        reward, w_drifted, turnover, fee, borrow, w_exec = chosen_out
        w_chosen = self.book.weights_at(global_t, eff_action) * eff_scale

        self._w_hidden = w_drifted
        if self.execution == "next_open":
            intra = np.expm1(self.universe.open_to_close_ret[global_t + 1])
            intra_wealth = max(1.0 + float(np.dot(w_exec, intra)), 1e-8)
            self.w = (w_exec * (1.0 + intra)) / intra_wealth
        else:
            self.w = w_drifted.copy()
        self.last_action = eff_action
        self.i += 1

        st = self.stats
        st.rewards.append(reward)
        st.equity *= float(np.exp(reward))
        st.peak = max(st.peak, st.equity)
        st.max_drawdown = max(st.max_drawdown, 1.0 - st.equity / st.peak)
        done = self.i >= self._end

        info = {
            "index": self.i,
            "global_index": global_t,
            "date": self.universe.dates[global_t],
            "action": eff_action,
            "action_name": self.book.action_names[eff_action],
            "weights": w_chosen.copy(),
            "position": float(w_chosen.sum()),
            "gross_leverage": float(np.abs(w_chosen).sum()),
            # Market-volatility information available when the next decision is
            # made (close t+1). In next-open mode the reward itself extends to
            # open t+2, but using that future overnight return for risk sizing
            # would leak information into the next close decision.
            "mu": float(self._mkt_mu[min(global_t + 1, self.universe.n_bars - 1)]),
            "turnover": turnover,
            "fee": fee,
            "borrow": borrow,
            "reward": reward,
            "cf_rewards": cf_rewards,
            "equity": st.equity,
            "daily_loss": max(0.0, -reward),
            "drawdown": 1.0 - st.equity / st.peak,
            "halted": self._forced_flat,
        }
        return self.obs(), reward, done, info
