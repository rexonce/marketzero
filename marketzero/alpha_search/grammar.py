"""Strictly causal symbolic alpha expression grammar for multi-stock panels.

Every terminal and operator maps (T, N) float64 panels -> (T, N) float64 panels
such that row `t` depends exclusively on bars <= `t` (known at the close of
day `t`). No operator ever peeks at future rows or uses full-sample statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..equities import EquityUniverse

# Terminal feature names extracted causally from an EquityUniverse
TERMINALS: tuple[str, ...] = (
    "ret1",
    "ret5",
    "ret20",
    "gap",
    "intraday",
    "hl_range",
    "dvol_ratio",
    "close_pos",
    "parkinson_vol",
    "gk_vol",
    "amihud",
    "idio_ret5",
    "idio_ret20",
    "overnight_spread",
    "vol_ratio",
)

UNARY_OPS: tuple[str, ...] = (
    "neg",
    "abs",
    "sign",
    "log1p_abs",
    "cs_rank",
    "cs_zscore",
    "cs_demean",
)

ROLLING_OPS: tuple[str, ...] = (
    "ts_mean",
    "ts_std",
    "ts_zscore",
    "ts_delta",
    "ts_rank",
    "ts_ema",
    "ts_decay",
    "ts_max",
    "ts_min",
    "ts_skew",
)

BINARY_OPS: tuple[str, ...] = (
    "add",
    "sub",
    "mul",
    "div",
    "max2",
    "min2",
)

BINARY_ROLLING_OPS: tuple[str, ...] = (
    "ts_corr",
)

WINDOWS: tuple[int, ...] = (5, 10, 20, 60)


def _clean(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)


def extract_base_panels(universe: EquityUniverse) -> dict[str, np.ndarray]:
    """Compute strictly causal (T, N) terminal panels from an EquityUniverse."""
    op = np.maximum(universe.open, 1e-12)
    cl = np.maximum(universe.close, 1e-12)
    hi = np.maximum(universe.high, 1e-12)
    lo = np.maximum(universe.low, 1e-12)
    vo = np.maximum(universe.volume, 0.0)
    T, N = cl.shape

    def _log_ret_k(k: int) -> np.ndarray:
        out = np.zeros((T, N), dtype=np.float64)
        if T > k:
            out[k:] = np.log(cl[k:] / cl[:-k])
        return out

    ret1 = _clean(universe.close_to_close_ret)
    ret5 = _clean(_log_ret_k(5))
    ret20 = _clean(_log_ret_k(20))
    gap = _clean(universe.close_to_open_ret)
    intraday = _clean(universe.open_to_close_ret)

    dvol = vo * cl
    dvol_ma20 = pd.DataFrame(dvol).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    dvol_ratio = np.log((dvol + 1.0) / (dvol_ma20 + 1.0))
    hl_range = (hi - lo) / cl
    close_pos = (cl - lo) / (hi - lo + 1e-12) - 0.5

    # Institutional OHLC volatility, microstructure, and market-relative terminals
    log_hl = np.log(np.maximum(hi / lo, 1.0))
    log_co = np.log(cl / op)
    parkinson_vol = np.sqrt(np.maximum(0.0, (log_hl ** 2) / (4.0 * np.log(2.0))))
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    gk_vol = np.sqrt(np.maximum(0.0, gk_var))
    amihud = np.log1p(np.abs(ret1) / (dvol * 1e-6 + 1.0))
    active = universe.active.astype(bool) if universe.active is not None else np.ones_like(ret1, dtype=bool)
    active_count = np.maximum(active.sum(axis=1, keepdims=True), 1)
    mkt5 = np.where(active, ret5, 0.0).sum(axis=1, keepdims=True) / active_count
    mkt20 = np.where(active, ret20, 0.0).sum(axis=1, keepdims=True) / active_count
    idio_ret5 = np.where(active, ret5 - mkt5, 0.0)
    idio_ret20 = np.where(active, ret20 - mkt20, 0.0)
    overnight_spread = gap - intraday
    std5 = _ts_std(ret1, 5)
    std20 = _ts_std(ret1, 20)
    vol_ratio = np.clip(std5 / np.maximum(std20, 1e-4), 0.0, 5.0)

    return {
        "ret1": ret1,
        "ret5": ret5,
        "ret20": ret20,
        "gap": gap,
        "intraday": intraday,
        "hl_range": _clean(hl_range),
        "dvol_ratio": _clean(dvol_ratio),
        "close_pos": _clean(close_pos),
        "parkinson_vol": _clean(parkinson_vol),
        "gk_vol": _clean(gk_vol),
        "amihud": _clean(amihud),
        "idio_ret5": _clean(idio_ret5),
        "idio_ret20": _clean(idio_ret20),
        "overnight_spread": _clean(overnight_spread),
        "vol_ratio": _clean(vol_ratio),
    }


# -- Causal cross-sectional & time-series operators ---------------------------

def _cs_rank(x: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [-0.5, +0.5] across N stocks per day."""
    T, N = x.shape
    if N <= 1:
        return np.zeros_like(x)
    # Use pandas average-tie ranking along axis=1 (strictly within each row t)
    df = pd.DataFrame(x)
    r = df.rank(axis=1, method="average").to_numpy(dtype=np.float64)
    return (r - 1.0) / (N - 1.0) - 0.5


def _cs_zscore(x: np.ndarray) -> np.ndarray:
    if x.shape[1] <= 1:
        return np.zeros_like(x)
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-8)
    return np.clip((x - mu) / sd, -5.0, 5.0)


def _cs_demean(x: np.ndarray) -> np.ndarray:
    if x.shape[1] <= 1:
        return np.zeros_like(x)
    return x - x.mean(axis=1, keepdims=True)


def _ts_mean(x: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, min_periods=1).mean().to_numpy(dtype=np.float64)


def _ts_std(x: np.ndarray, w: int) -> np.ndarray:
    out = pd.DataFrame(x).rolling(w, min_periods=2).std(ddof=0).to_numpy(dtype=np.float64)
    return _clean(out)


def _ts_zscore(x: np.ndarray, w: int) -> np.ndarray:
    mu = _ts_mean(x, w)
    sd = np.maximum(_ts_std(x, w), 1e-8)
    return np.clip((x - mu) / sd, -5.0, 5.0)


def _ts_delta(x: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(x)
    if x.shape[0] > w:
        out[w:] = x[w:] - x[:-w]
    return out


def _ts_rank(x: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal rolling percentile rank of x[t] within x[t-w+1:t+1]."""
    T, N = x.shape
    out = np.zeros((T, N), dtype=np.float64)
    for t in range(1, T):
        lo = max(0, t - w + 1)
        win = x[lo:t + 1]
        cur = x[t:t + 1]
        lt = (win < cur).sum(axis=0)
        eq = (win == cur).sum(axis=0)
        denom = max(win.shape[0] - 1, 1)
        out[t] = (lt + 0.5 * (eq - 1.0)) / denom - 0.5
    return out


def _ts_ema(x: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(x).ewm(span=w, adjust=False).mean().to_numpy(dtype=np.float64)


def _ts_decay(x: np.ndarray, w: int) -> np.ndarray:
    """Linearly-weighted causal moving average over the last `w` bars."""
    T, N = x.shape
    weights = np.arange(1, w + 1, dtype=np.float64)
    out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        lo = max(0, t - w + 1)
        seg = x[lo:t + 1]
        wt = weights[-seg.shape[0]:]
        out[t] = (seg * wt[:, None]).sum(axis=0) / wt.sum()
    return out


def _ts_corr(a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal rolling Pearson correlation per asset over `w` bars."""
    df_a = pd.DataFrame(a)
    df_b = pd.DataFrame(b)
    corr = df_a.rolling(w, min_periods=3).corr(df_b)
    return np.clip(_clean(corr.to_numpy(dtype=np.float64)), -1.0, 1.0)


def _ts_max(x: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, min_periods=1).max().to_numpy(dtype=np.float64)


def _ts_min(x: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, min_periods=1).min().to_numpy(dtype=np.float64)


def _ts_skew(x: np.ndarray, w: int) -> np.ndarray:
    out = pd.DataFrame(x).rolling(w, min_periods=4).skew().to_numpy(dtype=np.float64)
    return np.clip(_clean(out), -5.0, 5.0)


def _protected_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.where(b >= 0.0, b + 1e-4, b - 1e-4)
    return np.clip(a / denom, -1e3, 1e3)


# -- Expression AST -----------------------------------------------------------

@dataclass(frozen=True)
class AlphaExpr:
    """Immutable symbolic alpha expression tree."""
    op: str
    args: tuple["AlphaExpr", ...] = ()
    window: int | None = None

    def is_terminal(self) -> bool:
        return len(self.args) == 0 and self.window is None

    def depth(self) -> int:
        if not self.args:
            return 1
        return 1 + max(a.depth() for a in self.args)

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def to_formula(self) -> str:
        if not self.args:
            return self.op
        inner = ", ".join(a.to_formula() for a in self.args)
        if self.window is not None:
            return f"{self.op}({inner}, {self.window})"
        return f"{self.op}({inner})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "args": [a.to_dict() for a in self.args],
            "window": self.window,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AlphaExpr":
        return cls(
            op=str(d["op"]),
            args=tuple(cls.from_dict(a) for a in d.get("args", ())),
            window=int(d["window"]) if d.get("window") is not None else None,
        )

    def evaluate(self, panels: dict[str, np.ndarray]) -> np.ndarray:
        if not self.args:
            if self.op not in panels:
                raise KeyError(f"unknown terminal feature: {self.op}")
            return panels[self.op].copy()

        if self.op in UNARY_OPS:
            x = self.args[0].evaluate(panels)
            if self.op == "neg":
                out = -x
            elif self.op == "abs":
                out = np.abs(x)
            elif self.op == "sign":
                out = np.sign(x)
            elif self.op == "log1p_abs":
                out = np.sign(x) * np.log1p(np.abs(x))
            elif self.op == "cs_rank":
                out = _cs_rank(x)
            elif self.op == "cs_zscore":
                out = _cs_zscore(x)
            elif self.op == "cs_demean":
                out = _cs_demean(x)
            else:
                raise ValueError(f"unsupported unary op: {self.op}")
            return _clean(out)

        if self.op in ROLLING_OPS:
            assert self.window is not None
            x = self.args[0].evaluate(panels)
            w = self.window
            if self.op == "ts_mean":
                out = _ts_mean(x, w)
            elif self.op == "ts_std":
                out = _ts_std(x, w)
            elif self.op == "ts_zscore":
                out = _ts_zscore(x, w)
            elif self.op == "ts_delta":
                out = _ts_delta(x, w)
            elif self.op == "ts_rank":
                out = _ts_rank(x, w)
            elif self.op == "ts_ema":
                out = _ts_ema(x, w)
            elif self.op == "ts_decay":
                out = _ts_decay(x, w)
            elif self.op == "ts_max":
                out = _ts_max(x, w)
            elif self.op == "ts_min":
                out = _ts_min(x, w)
            elif self.op == "ts_skew":
                out = _ts_skew(x, w)
            else:
                raise ValueError(f"unsupported rolling op: {self.op}")
            return _clean(out)

        if self.op in BINARY_OPS:
            a = self.args[0].evaluate(panels)
            b = self.args[1].evaluate(panels)
            if self.op == "add":
                out = a + b
            elif self.op == "sub":
                out = a - b
            elif self.op == "mul":
                out = np.clip(a * b, -1e4, 1e4)
            elif self.op == "div":
                out = _protected_div(a, b)
            elif self.op == "max2":
                out = np.maximum(a, b)
            elif self.op == "min2":
                out = np.minimum(a, b)
            else:
                raise ValueError(f"unsupported binary op: {self.op}")
            return _clean(out)

        if self.op in BINARY_ROLLING_OPS:
            assert self.window is not None
            a = self.args[0].evaluate(panels)
            b = self.args[1].evaluate(panels)
            if self.op == "ts_corr":
                return _clean(_ts_corr(a, b, self.window))
            raise ValueError(f"unsupported binary rolling op: {self.op}")

        raise ValueError(f"unknown operator: {self.op}")


# -- Seeded expression generation, mutation, and crossover --------------------

def random_expr(rng: np.random.Generator, max_depth: int = 4,
                terminals: tuple[str, ...] = TERMINALS,
                min_depth: int = 2) -> AlphaExpr:
    """Sample a random valid symbolic alpha expression tree."""
    if max_depth <= 1 or (min_depth <= 1 and rng.random() < 0.28):
        return AlphaExpr(str(terminals[int(rng.integers(0, len(terminals)))]))

    kind = float(rng.random())
    next_min = max(1, min_depth - 1)
    if kind < 0.30:
        op = str(UNARY_OPS[int(rng.integers(0, len(UNARY_OPS)))])
        return AlphaExpr(op, (random_expr(rng, max_depth - 1, terminals, next_min),))
    if kind < 0.60:
        op = str(ROLLING_OPS[int(rng.integers(0, len(ROLLING_OPS)))])
        w = int(WINDOWS[int(rng.integers(0, len(WINDOWS)))])
        return AlphaExpr(op, (random_expr(rng, max_depth - 1, terminals, next_min),), window=w)
    if kind < 0.90:
        op = str(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
        a = random_expr(rng, max_depth - 1, terminals, next_min)
        b = random_expr(rng, max_depth - 1, terminals, next_min)
        return AlphaExpr(op, (a, b))
    op = str(BINARY_ROLLING_OPS[int(rng.integers(0, len(BINARY_ROLLING_OPS)))])
    w = int(WINDOWS[int(rng.integers(0, len(WINDOWS)))])
    a = random_expr(rng, max_depth - 1, terminals, next_min)
    b = random_expr(rng, max_depth - 1, terminals, next_min)
    return AlphaExpr(op, (a, b), window=w)


def _iter_paths(expr: AlphaExpr, prefix: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], AlphaExpr]]:
    out = [(prefix, expr)]
    for idx, child in enumerate(expr.args):
        out.extend(_iter_paths(child, prefix + (idx,)))
    return out


def _replace_at(expr: AlphaExpr, path: tuple[int, ...], replacement: AlphaExpr) -> AlphaExpr:
    if not path:
        return replacement
    idx = path[0]
    new_args = list(expr.args)
    new_args[idx] = _replace_at(new_args[idx], path[1:], replacement)
    return AlphaExpr(expr.op, tuple(new_args), window=expr.window)


def mutate_expr(expr: AlphaExpr, rng: np.random.Generator,
                max_depth: int = 4,
                terminals: tuple[str, ...] = TERMINALS) -> AlphaExpr:
    """Mutate a random node (point operator/window change or subtree replacement)."""
    nodes = _iter_paths(expr)
    path, target = nodes[int(rng.integers(0, len(nodes)))]
    rem_depth = max(1, max_depth - len(path))

    # 35% point mutation (preserve arity), 35% wrap target with a causal unary/rolling op
    # (lets evolution refine strong terminals like gap -> ts_mean(gap, 5)), 30% fresh subtree
    u = float(rng.random())
    if u < 0.35:
        if target.is_terminal():
            new_term = str(terminals[int(rng.integers(0, len(terminals)))])
            cand = AlphaExpr(new_term)
        elif target.op in UNARY_OPS:
            op = str(UNARY_OPS[int(rng.integers(0, len(UNARY_OPS)))])
            cand = AlphaExpr(op, target.args)
        elif target.op in ROLLING_OPS:
            op = str(ROLLING_OPS[int(rng.integers(0, len(ROLLING_OPS)))])
            w = int(WINDOWS[int(rng.integers(0, len(WINDOWS)))])
            cand = AlphaExpr(op, target.args, window=w)
        elif target.op in BINARY_OPS:
            op = str(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
            cand = AlphaExpr(op, target.args)
        else:
            w = int(WINDOWS[int(rng.integers(0, len(WINDOWS)))])
            cand = AlphaExpr(target.op, target.args, window=w)
    elif u < 0.70 and len(path) + target.depth() + 1 <= max_depth:
        if rng.random() < 0.65:
            op = str(ROLLING_OPS[int(rng.integers(0, len(ROLLING_OPS)))])
            w = int(WINDOWS[int(rng.integers(0, len(WINDOWS)))])
            cand = AlphaExpr(op, (target,), window=w)
        else:
            op = str(UNARY_OPS[int(rng.integers(0, len(UNARY_OPS)))])
            cand = AlphaExpr(op, (target,))
    else:
        cand = random_expr(rng, max_depth=rem_depth, terminals=terminals, min_depth=1)

    out = _replace_at(expr, path, cand)
    return out if out.depth() <= max_depth else expr


def crossover_expr(parent_a: AlphaExpr, parent_b: AlphaExpr,
                   rng: np.random.Generator,
                   max_depth: int = 4) -> AlphaExpr:
    """Subtree crossover producing a valid child within `max_depth`."""
    nodes_a = _iter_paths(parent_a)
    nodes_b = _iter_paths(parent_b)
    for _ in range(8):
        path_a, _ = nodes_a[int(rng.integers(0, len(nodes_a)))]
        _, sub_b = nodes_b[int(rng.integers(0, len(nodes_b)))]
        if len(path_a) + sub_b.depth() <= max_depth:
            return _replace_at(parent_a, path_a, sub_b)
    return parent_a
