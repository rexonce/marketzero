"""Leakage-free cross-sectional alpha evaluation metrics aligned with PortfolioEnv."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..equities import EquityUniverse


@dataclass
class AlphaMetrics:
    ic_mean: float
    ic_ir: float
    net_sharpe: float
    turnover: float
    stability: float
    total_return: float
    n_days: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "ic_mean": round(self.ic_mean, 5),
            "ic_ir": round(self.ic_ir, 4),
            "net_sharpe": round(self.net_sharpe, 4),
            "turnover": round(self.turnover, 4),
            "stability": round(self.stability, 4),
            "total_return": round(self.total_return, 4),
            "n_days": self.n_days,
        }


def forward_returns(universe: EquityUniverse,
                    execution: str = "next_open") -> tuple[np.ndarray, int]:
    """Return `(fwd_ret, valid_end)` matching `PortfolioEnv` execution semantics.

    - `execution == "next_open"`: signal at close[t] fills at open[t+1] and
      earns `open_to_open_ret[t+2] = log(open[t+2] / open[t+1])`.
    - `execution == "close"`: signal at close[t] fills at close[t] and earns
      `close_to_close_ret[t+1] = log(close[t+1] / close[t])`.
    """
    if execution not in ("next_open", "close"):
        raise ValueError(f"execution must be 'next_open' or 'close', got {execution!r}")
    T, N = universe.n_bars, universe.n_assets
    offset = 2 if execution == "next_open" else 1
    valid_end = max(0, T - offset)
    fwd = np.zeros((T, N), dtype=np.float64)
    src = universe.open_to_open_ret if execution == "next_open" else universe.close_to_close_ret
    if valid_end > 0:
        fwd[:valid_end] = src[offset:]
    return fwd, valid_end


def signal_to_weights(signal: np.ndarray, long_only: bool = False) -> np.ndarray:
    """Convert a (K, N) cross-sectional signal slice into unit-gross weights."""
    s = np.nan_to_num(np.asarray(signal, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if s.ndim == 1:
        s = s[None, :]
        squeeze = True
    else:
        squeeze = False

    if long_only:
        shifted = s - s.min(axis=1, keepdims=True)
        denom = shifted.sum(axis=1, keepdims=True)
        w = np.where(denom > 1e-12, shifted / np.maximum(denom, 1e-12), 0.0)
    else:
        centered = s - s.mean(axis=1, keepdims=True)
        denom = np.abs(centered).sum(axis=1, keepdims=True)
        w = np.where(denom > 1e-12, centered / np.maximum(denom, 1e-12), 0.0)

    return w[0] if squeeze else w


def rank_ic_series(signal: np.ndarray, fwd_ret: np.ndarray,
                   start: int, end: int) -> np.ndarray:
    """Daily cross-sectional Spearman rank correlation on `[start, end)`."""
    if end <= start or signal.shape[1] < 2:
        return np.zeros(0, dtype=np.float64)
    s_rank = pd.DataFrame(signal[start:end]).rank(axis=1, method="average").to_numpy(dtype=np.float64)
    r_rank = pd.DataFrame(fwd_ret[start:end]).rank(axis=1, method="average").to_numpy(dtype=np.float64)
    s_c = s_rank - s_rank.mean(axis=1, keepdims=True)
    r_c = r_rank - r_rank.mean(axis=1, keepdims=True)
    num = (s_c * r_c).sum(axis=1)
    den = np.sqrt((s_c ** 2).sum(axis=1) * (r_c ** 2).sum(axis=1))
    ic = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return np.clip(ic, -1.0, 1.0)


def _annualized_sharpe(bar_rets: np.ndarray, bars_per_year: int) -> float:
    if len(bar_rets) < 2:
        return 0.0
    sd = float(bar_rets.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(bar_rets.mean() / sd * np.sqrt(bars_per_year))


def evaluate_alpha(signal: np.ndarray, fwd_ret: np.ndarray,
                   start: int, end: int,
                   fee_rate: float = 0.0005,
                   slippage_rate: float = 0.0005,
                   long_only: bool = False,
                   bars_per_year: int = 252,
                   short_borrow_rate: float = 0.0,
                   rebalance_band: float = 0.0) -> AlphaMetrics:
    """Evaluate a (T, N) alpha signal on `[start, end)` with drift-aware costs."""
    end = min(end, signal.shape[0], fwd_ret.shape[0])
    start = max(0, start)
    K = end - start
    if K < 5:
        return AlphaMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, max(0, K))

    ic = rank_ic_series(signal, fwd_ret, start, end)
    ic_mean = float(ic.mean())
    ic_std = float(ic.std(ddof=1)) if len(ic) > 1 else 0.0
    ic_ir = float(ic_mean / ic_std) if ic_std > 1e-12 else 0.0

    weights = signal_to_weights(signal[start:end], long_only=long_only)
    simple_rets = np.expm1(fwd_ret[start:end])
    cost_rate = float(fee_rate + slippage_rate)

    N = signal.shape[1]
    w_prev = np.zeros(N, dtype=np.float64)
    bar_log_rets = np.zeros(K, dtype=np.float64)
    turnovers = np.zeros(K, dtype=np.float64)

    for i in range(K):
        w_t = weights[i]
        if rebalance_band > 0.0:
            dev = np.abs(w_t - w_prev)
            skip = (dev <= rebalance_band) & (w_t != 0.0)
            w_t = np.where(skip, w_prev, w_t)
        to = float(np.abs(w_t - w_prev).sum())
        turnovers[i] = to
        sr = simple_rets[i]
        wealth = max(1.0 + float(np.dot(w_t, sr)), 1e-8)
        short_notional = float(np.maximum(0.0, -w_t).sum())
        borrow = (float(short_borrow_rate) / max(1, bars_per_year)) * short_notional
        bar_log_rets[i] = float(np.log(wealth)) - cost_rate * to - borrow
        w_prev = (w_t * (1.0 + sr)) / wealth

    net_sharpe = _annualized_sharpe(bar_log_rets, bars_per_year)
    mid = K // 2
    s1 = _annualized_sharpe(bar_log_rets[:mid], bars_per_year)
    s2 = _annualized_sharpe(bar_log_rets[mid:], bars_per_year)
    stability = float(min(s1, s2))
    total_ret = float(np.expm1(bar_log_rets.sum()))

    return AlphaMetrics(
        ic_mean=ic_mean,
        ic_ir=ic_ir,
        net_sharpe=net_sharpe,
        turnover=float(turnovers.mean()),
        stability=stability,
        total_return=total_ret,
        n_days=K,
    )


def panel_correlation(sig_a: np.ndarray, sig_b: np.ndarray,
                      start: int, end: int) -> float:
    """Mean daily cross-sectional Pearson correlation between two signals."""
    if end <= start or sig_a.shape[1] < 2:
        return 0.0
    a = sig_a[start:end]
    b = sig_b[start:end]
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac ** 2).sum(axis=1) * (bc ** 2).sum(axis=1))
    valid = den > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.clip(num[valid] / den[valid], -1.0, 1.0).mean())
