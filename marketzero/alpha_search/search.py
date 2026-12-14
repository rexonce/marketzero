"""Multi-objective evolutionary alpha discovery engine and synergistic AlphaPool.

Inspired by AlphaGen (2023) and AlphaPareto (2026): searches a strictly causal
symbolic expression space on the training split only, enforces low cross-sectional
correlation between pool members, fits ridge combination weights on train only,
and reports strictly out-of-sample metrics after a purge gap.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..equities import EquityUniverse, compute_equity_features
from .grammar import (
    TERMINALS,
    AlphaExpr,
    crossover_expr,
    extract_base_panels,
    mutate_expr,
    random_expr,
)
from .metrics import (
    AlphaMetrics,
    evaluate_alpha,
    forward_returns,
    panel_correlation,
)


@dataclass
class SearchConfig:
    population_size: int = 32
    generations: int = 10
    max_depth: int = 4
    pool_size: int = 6
    max_corr: float = 0.55
    tournament_k: int = 4
    elite_frac: float = 0.20
    crossover_prob: float = 0.55
    seed: int = 42

    # Split & execution discipline
    execution: str = "next_open"
    warmup_bars: int = 60
    train_frac: float = 0.65
    purge_bars: int = 5
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0005
    long_only: bool = False
    bars_per_year: int = 252
    short_borrow_rate: float = 0.0
    signal_smooth_span: float = 1.0      # causal EMA span matching deployment book
    rebalance_band: float = 0.0          # no-trade band matching deployment execution

    # Validation-aware pool purification. Validation is for model selection;
    # final evidence must still come from the untouched holdout / forward paper log.
    validation_prune: bool = True
    train_min_ic: float = 0.005
    train_min_net_sharpe: float = 0.0
    train_min_stability: float = 0.0
    validation_min_ic: float = 0.005
    validation_min_net_sharpe: float = 0.25
    validation_min_ic_t: float = 0.0
    validation_min_sharpe_t: float = 0.0

    # Multi-objective fitness weights (train split only)
    w_ic_ir: float = 2.0
    w_sharpe: float = 0.6
    w_stability: float = 0.4
    w_corr_penalty: float = 1.0
    w_turnover: float = 0.25
    w_complexity: float = 0.03
    ridge_alpha: float = 5.0
    fitness_folds: int = 3              # purged folds inside train for fitness
    w_fold_consistency: float = 0.5     # penalty on cross-fold dispersion


def causal_ema_panel(x: np.ndarray, span: float) -> np.ndarray:
    """Causal exponential moving average of a `(T, N)` signal panel."""
    x = np.asarray(x, dtype=np.float64)
    if span <= 1.0:
        return x
    return pd.DataFrame(x).ewm(span=span, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)


def deployment_alpha_signal(signal: np.ndarray, span: float) -> np.ndarray:
    """Transform a raw factor exactly like the production composite pipeline.

    `AlphaPool.composite_signal` first cross-sectionally z-scores each raw factor;
    `build_action_book` then applies a causal time-series EMA. Because the
    cross-sectional mean/std vary through time, these operations do not commute.
    """
    return causal_ema_panel(_cs_zscore_panel(np.asarray(signal, dtype=np.float64)), span)


@dataclass
class DiscoveredAlpha:
    expr: AlphaExpr
    sign: int
    weight: float
    train_score: float
    train_metrics: AlphaMetrics
    val_metrics: AlphaMetrics

    @property
    def formula(self) -> str:
        prefix = "-" if self.sign < 0 else ""
        return f"{prefix}{self.expr.to_formula()}"

    def evaluate(self, panels: dict[str, np.ndarray]) -> np.ndarray:
        return float(self.sign) * self.expr.evaluate(panels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "expr": self.expr.to_dict(),
            "sign": int(self.sign),
            "weight": float(self.weight),
            "train_score": float(self.train_score),
            "train_metrics": self.train_metrics.to_dict(),
            "val_metrics": self.val_metrics.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DiscoveredAlpha":
        def _m(md: dict[str, Any]) -> AlphaMetrics:
            return AlphaMetrics(
                ic_mean=float(md["ic_mean"]),
                ic_ir=float(md["ic_ir"]),
                net_sharpe=float(md["net_sharpe"]),
                turnover=float(md["turnover"]),
                stability=float(md["stability"]),
                total_return=float(md["total_return"]),
                n_days=int(md["n_days"]),
            )

        return cls(
            expr=AlphaExpr.from_dict(d["expr"]),
            sign=int(d["sign"]),
            weight=float(d["weight"]),
            train_score=float(d["train_score"]),
            train_metrics=_m(d["train_metrics"]),
            val_metrics=_m(d["val_metrics"]),
        )


def _cs_zscore_panel(x: np.ndarray) -> np.ndarray:
    if x.shape[1] <= 1:
        return np.zeros_like(x)
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-8)
    return np.clip((x - mu) / sd, -5.0, 5.0)


@dataclass
class AlphaPool:
    """Diverse, low-correlation pool of discovered symbolic alpha factors."""
    factors: list[DiscoveredAlpha] = field(default_factory=list)
    train_metrics: AlphaMetrics | None = None
    val_metrics: AlphaMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.factors)

    def composite_signal(self, panels: dict[str, np.ndarray]) -> np.ndarray:
        """Weighted sum of cross-sectionally standardized factor panels (causal)."""
        if not self.factors:
            sample = next(iter(panels.values()))
            return np.zeros_like(sample)
        acc = np.zeros_like(next(iter(panels.values())), dtype=np.float64)
        for f in self.factors:
            acc += f.weight * _cs_zscore_panel(f.evaluate(panels))
        return acc

    def transform(self, universe: EquityUniverse,
                  include_composite: bool = True) -> tuple[np.ndarray, list[str]]:
        """Evaluate the pool causally on `universe` -> `(T, N, K)` feature tensor."""
        panels = extract_base_panels(universe)
        T, N = universe.n_bars, universe.n_assets
        if not self.factors:
            return np.zeros((T, N, 0), dtype=np.float32), []

        cols: list[np.ndarray] = []
        names: list[str] = []
        for idx, f in enumerate(self.factors):
            cols.append(_cs_zscore_panel(f.evaluate(panels)))
            names.append(f"alpha_{idx}")
        if include_composite:
            cols.append(_cs_zscore_panel(self.composite_signal(panels)))
            names.append("alpha_pool_composite")
        out = np.stack(cols, axis=-1).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), names

    def to_dict(self) -> dict[str, Any]:
        return {
            "factors": [f.to_dict() for f in self.factors],
            "train_metrics": self.train_metrics.to_dict() if self.train_metrics else None,
            "val_metrics": self.val_metrics.to_dict() if self.val_metrics else None,
            "metadata": dict(self.metadata),
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "AlphaPool":
        data = json.loads(Path(path).read_text(encoding="utf-8"))

        def _opt_m(md: dict[str, Any] | None) -> AlphaMetrics | None:
            if not md:
                return None
            return AlphaMetrics(
                ic_mean=float(md["ic_mean"]),
                ic_ir=float(md["ic_ir"]),
                net_sharpe=float(md["net_sharpe"]),
                turnover=float(md["turnover"]),
                stability=float(md["stability"]),
                total_return=float(md["total_return"]),
                n_days=int(md["n_days"]),
            )

        return cls(
            factors=[DiscoveredAlpha.from_dict(fd) for fd in data.get("factors", [])],
            train_metrics=_opt_m(data.get("train_metrics")),
            val_metrics=_opt_m(data.get("val_metrics")),
            metadata=dict(data.get("metadata", {})),
        )


def augment_equity_features(universe: EquityUniverse, pool: AlphaPool,
                            feat_window: int = 5) -> tuple[np.ndarray, list[str]]:
    """Concatenate base equity panel features with a discovered AlphaPool's causal signals."""
    base, base_names = compute_equity_features(universe, feat_window=feat_window)
    alpha_f, alpha_names = pool.transform(universe, include_composite=True)
    if alpha_f.shape[-1] == 0:
        return base, base_names
    return np.concatenate([base, alpha_f], axis=-1), base_names + alpha_names


def _fit_ridge_weights(signals: list[np.ndarray], fwd_ret: np.ndarray,
                       start: int, end: int, ridge: float) -> np.ndarray:
    """Fit L2-regularized non-negative pool weights strictly on `[start, end)`."""
    K = len(signals)
    if K == 0:
        return np.zeros(0, dtype=np.float64)
    if K == 1:
        return np.ones(1, dtype=np.float64)

    # `signals` are already deployment-aligned (cross-sectionally z-scored,
    # sign-oriented, then causally smoothed). Re-z-scoring after smoothing would
    # change their time-varying scale and no longer match production composition.
    X_cols = [s[start:end].reshape(-1) for s in signals]
    X = np.stack(X_cols, axis=1)
    y_mat = fwd_ret[start:end]
    y = (y_mat - y_mat.mean(axis=1, keepdims=True)).reshape(-1)

    A = X.T @ X + max(float(ridge), 1e-6) * np.eye(K, dtype=np.float64)
    b = X.T @ y
    w = np.linalg.solve(A, b)
    # Keep positive-contribution factors (all candidates are already sign-oriented
    # on train); fall back to uniform if ridge returns all <= 0
    w = np.maximum(w, 0.0)
    total = float(w.sum())
    if total <= 1e-12:
        return np.full(K, 1.0 / K, dtype=np.float64)
    return w / total


def validation_ic_tstat(m: AlphaMetrics) -> float:
    """Approximate cross-sectional IC t-statistic from mean/std over bars."""
    return float(m.ic_ir * np.sqrt(max(1, m.n_days)))


def validation_sharpe_tstat(m: AlphaMetrics, bars_per_year: int) -> float:
    """Approximate t-statistic of an annualized Sharpe over `n_days` bars."""
    return float((m.net_sharpe / np.sqrt(max(1, bars_per_year))) * np.sqrt(max(1, m.n_days)))


def validation_metrics_pass(m: AlphaMetrics, cfg: SearchConfig) -> bool:
    return bool(
        m.ic_mean >= cfg.validation_min_ic
        and m.net_sharpe >= cfg.validation_min_net_sharpe
        and validation_ic_tstat(m) >= cfg.validation_min_ic_t
        and validation_sharpe_tstat(m, cfg.bars_per_year) >= cfg.validation_min_sharpe_t
    )


def cross_sectional_dispersion_fraction(signal: np.ndarray, start: int, end: int,
                                        eps: float = 1e-12) -> float:
    """Fraction of bars with meaningful cross-sectional dispersion.

    A signal constant across all assets at a bar has no tradable cross-sectional
    ranking even if it varies over time. The previous pool selection measured
    the scalar stddev of the whole `(time, asset)` slice, which let such
    degenerate expressions pass whenever they changed from bar to bar.
    """
    x = np.asarray(signal, dtype=np.float64)
    if start >= end:
        return 0.0
    cs_std = np.std(x[start:end], axis=1)
    return float(np.mean(cs_std > eps))


class AlphaSearchEngine:
    """Evolutionary multi-objective alpha discovery engine."""

    def __init__(self, cfg: SearchConfig | None = None,
                 terminals: tuple[str, ...] = TERMINALS):
        self.cfg = cfg or SearchConfig()
        self.terminals = terminals

    def _score_candidate(
        self,
        expr: AlphaExpr,
        panels: dict[str, np.ndarray],
        fwd_ret: np.ndarray,
        train_start: int,
        train_end: int,
        pool_signals: list[tuple[str, np.ndarray]],
    ) -> tuple[float, float, int, AlphaMetrics, np.ndarray]:
        cfg = self.cfg
        raw = deployment_alpha_signal(expr.evaluate(panels), cfg.signal_smooth_span)
        # Orient sign strictly on the training slice, using the same causal
        # z-score-then-EMA transformation as the production action book.
        m_pos = evaluate_alpha(
            raw, fwd_ret, train_start, train_end,
            fee_rate=cfg.fee_rate, slippage_rate=cfg.slippage_rate,
            long_only=cfg.long_only, bars_per_year=cfg.bars_per_year,
            short_borrow_rate=cfg.short_borrow_rate,
            rebalance_band=cfg.rebalance_band,
        )
        if m_pos.ic_mean < 0.0:
            sign = -1
            sig = -raw
            m = evaluate_alpha(
                sig, fwd_ret, train_start, train_end,
                fee_rate=cfg.fee_rate, slippage_rate=cfg.slippage_rate,
                long_only=cfg.long_only, bars_per_year=cfg.bars_per_year,
                short_borrow_rate=cfg.short_borrow_rate,
                rebalance_band=cfg.rebalance_band,
            )
        else:
            sign = 1
            sig = raw
            m = m_pos

        formula = expr.to_formula()
        max_c = 0.0
        for pk, ps in pool_signals:
            if pk == formula:
                continue
            c = abs(panel_correlation(sig, ps, train_start, train_end))
            if c > max_c:
                max_c = c

        # ---- purged k-fold fitness aggregation ----
        # Selection on a single contiguous window rewards formulas fitted to
        # that window's noise. Noise does not replicate across folds; genuine
        # signal does. Fitness therefore uses mean - penalty*std across purged
        # folds strictly inside the training span (val stays untouched).
        k_folds = max(1, int(getattr(cfg, "fitness_folds", 1)))
        if k_folds > 1:
            span = train_end - train_start
            fold_len = max(20, span // k_folds)
            purge = min(5, max(1, fold_len // 10))
            f_icir, f_sharpe, f_stab, f_turn = [], [], [], []
            for k in range(k_folds):
                fs = train_start + k * fold_len
                fe = fs + fold_len if k < k_folds - 1 else train_end
                fe = max(fs + 10, fe - purge)          # purge fwd-return bleed
                fm = evaluate_alpha(
                    sig, fwd_ret, fs, fe,
                    fee_rate=cfg.fee_rate, slippage_rate=cfg.slippage_rate,
                    long_only=cfg.long_only, bars_per_year=cfg.bars_per_year,
                    short_borrow_rate=cfg.short_borrow_rate,
                    rebalance_band=cfg.rebalance_band,
                )
                f_icir.append(fm.ic_ir)
                f_sharpe.append(fm.net_sharpe)
                f_stab.append(fm.stability)
                f_turn.append(fm.turnover)
            pc = float(getattr(cfg, "w_fold_consistency", 0.5))
            fit_icir = float(np.mean(f_icir)) - pc * float(np.std(f_icir))
            fit_sharpe = float(np.mean(f_sharpe)) - pc * float(np.std(f_sharpe))
            fit_stab = float(np.mean(f_stab))
            fit_turn = float(np.mean(f_turn))
        else:
            fit_icir, fit_sharpe, fit_stab, fit_turn = (
                m.ic_ir, m.net_sharpe, m.stability, m.turnover)

        base_score = (
            cfg.w_ic_ir * fit_icir
            + cfg.w_sharpe * fit_sharpe
            + cfg.w_stability * fit_stab
            - cfg.w_turnover * fit_turn
            - cfg.w_complexity * float(expr.size())
        )
        search_score = base_score - cfg.w_corr_penalty * max_c
        return float(search_score), float(base_score), sign, m, sig

    def run(self, universe: EquityUniverse,
            extra_panels: dict[str, np.ndarray] | None = None) -> AlphaPool:
        """Run evolutionary alpha search on `universe` and return a validated AlphaPool."""
        cfg = self.cfg
        if universe.n_assets < 2:
            raise ValueError("AlphaSearchEngine requires at least 2 assets for cross-sectional ranking")

        panels = extract_base_panels(universe)
        if extra_panels:
            for k, v in extra_panels.items():
                panels[k] = np.nan_to_num(np.asarray(v, dtype=np.float64),
                                          nan=0.0, posinf=0.0, neginf=0.0)
        terminals = tuple(panels.keys())

        fwd_ret, valid_end = forward_returns(universe, execution=cfg.execution)
        train_start = min(cfg.warmup_bars, max(0, valid_end // 4))
        train_end = max(train_start + 20, int(valid_end * cfg.train_frac))
        val_start = min(valid_end, train_end + max(0, cfg.purge_bars))
        val_end = valid_end
        if train_end >= valid_end - 5:
            raise ValueError(
                f"universe too short ({universe.n_bars} bars) for warmup={train_start}, "
                f"train_frac={cfg.train_frac}, purge={cfg.purge_bars}"
            )

        rng = np.random.default_rng(cfg.seed)
        pop_size = max(1, int(cfg.population_size))
        # Seed population with terminals (capped at pop_size) + random expression trees
        if len(terminals) <= pop_size:
            pop: list[AlphaExpr] = [AlphaExpr(t) for t in terminals]
        else:
            pick = rng.choice(len(terminals), size=pop_size, replace=False)
            pop = [AlphaExpr(terminals[int(i)]) for i in pick]
        seen_init = {e.to_formula() for e in pop}
        while len(pop) < pop_size:
            cand = random_expr(rng, max_depth=cfg.max_depth, terminals=terminals)
            f = cand.to_formula()
            if f not in seen_init:
                seen_init.add(f)
                pop.append(cand)

        # Track best unique candidates discovered across all generations
        archive: dict[str, tuple[float, AlphaExpr, int, AlphaMetrics, np.ndarray]] = {}
        elite_n = min(pop_size, max(1, int(round(pop_size * cfg.elite_frac))))

        for _gen in range(cfg.generations):
            # Reference top archive signals as soft diversity anchor during search
            top_sigs = [
                (k, v[4])
                for k, v in sorted(archive.items(), key=lambda kv: kv[1][0], reverse=True)[:cfg.pool_size]
            ]
            scored: list[tuple[float, AlphaExpr, int, AlphaMetrics, np.ndarray]] = []
            for expr in pop:
                key = expr.to_formula()
                search_score, base_score, sign, m, sig = self._score_candidate(
                    expr, panels, fwd_ret, train_start, train_end, top_sigs
                )
                scored.append((search_score, expr, sign, m, sig))
                prev = archive.get(key)
                if prev is None or base_score > prev[0]:
                    archive[key] = (base_score, expr, sign, m, sig)

            scored.sort(key=lambda x: x[0], reverse=True)
            next_pop: list[AlphaExpr] = [rec[1] for rec in scored[:elite_n]]
            next_seen = {e.to_formula() for e in next_pop}

            def _tournament() -> AlphaExpr:
                idxs = rng.integers(0, len(scored), size=min(cfg.tournament_k, len(scored)))
                best_i = min(int(i) for i in idxs)  # scored is already sorted descending
                return scored[best_i][1]

            attempts = 0
            while len(next_pop) < cfg.population_size and attempts < cfg.population_size * 6:
                attempts += 1
                if rng.random() < cfg.crossover_prob:
                    child = crossover_expr(_tournament(), _tournament(), rng, max_depth=cfg.max_depth)
                    if rng.random() < 0.35:
                        child = mutate_expr(child, rng, max_depth=cfg.max_depth, terminals=terminals)
                else:
                    child = mutate_expr(_tournament(), rng, max_depth=cfg.max_depth, terminals=terminals)
                cf = child.to_formula()
                if cf not in next_seen:
                    next_seen.add(cf)
                    next_pop.append(child)

            while len(next_pop) < cfg.population_size:
                next_pop.append(random_expr(rng, max_depth=cfg.max_depth, terminals=terminals))
            pop = next_pop

        # Greedy diverse pool selection. Ranking/diversity use only the training
        # slice, but validation-rejected candidates are removed *before* the
        # pool cap and correlation exclusions are applied. Otherwise a failed
        # high-ranked expression can crowd out a lower-ranked validated cousin.
        ranked = sorted(archive.values(), key=lambda x: x[0], reverse=True)
        survivors: list[tuple[float, AlphaExpr, int, AlphaMetrics, AlphaMetrics, np.ndarray]] = []
        n_validation_screened = 0
        n_rejected_train_gate = 0
        n_rejected_dispersion = 0
        n_rejected_correlation = 0
        n_rejected_validation = 0
        for score, expr, sign, train_m, sig in ranked:
            if len(survivors) >= cfg.pool_size:
                break
            # Validation may confirm training evidence, never rescue a factor
            # that could not survive costs in-sample. Allowing validation to
            # rescue train-negative expressions selects regime-reversal noise.
            if (train_m.ic_mean < cfg.train_min_ic
                    or train_m.net_sharpe < cfg.train_min_net_sharpe
                    or train_m.stability < cfg.train_min_stability):
                n_rejected_train_gate += 1
                continue
            if cross_sectional_dispersion_fraction(sig, train_start, train_end) < 0.50:
                n_rejected_dispersion += 1
                continue
            too_corr = any(
                abs(panel_correlation(sig, s[5], train_start, train_end)) > cfg.max_corr
                for s in survivors
            )
            if too_corr:
                n_rejected_correlation += 1
                continue
            val_m = evaluate_alpha(
                sig, fwd_ret, val_start, val_end,
                fee_rate=cfg.fee_rate, slippage_rate=cfg.slippage_rate,
                long_only=cfg.long_only, bars_per_year=cfg.bars_per_year,
                short_borrow_rate=cfg.short_borrow_rate,
                rebalance_band=cfg.rebalance_band,
            )
            n_validation_screened += 1
            if cfg.validation_prune and not validation_metrics_pass(val_m, cfg):
                n_rejected_validation += 1
                continue
            survivors.append((score, expr, sign, train_m, val_m, sig))

        # Validation is used only for selection/pruning; the untouched benchmark
        # holdout and forward paper log remain the evidentiary tests.

        weights = _fit_ridge_weights(
            [s[5] for s in survivors], fwd_ret, train_start, train_end, cfg.ridge_alpha
        )

        factors: list[DiscoveredAlpha] = []
        for idx, (score, expr, sign, train_m, val_m, _sig) in enumerate(survivors):
            factors.append(DiscoveredAlpha(
                expr=expr,
                sign=sign,
                weight=float(weights[idx]),
                train_score=score,
                train_metrics=train_m,
                val_metrics=val_m,
            ))

        pool = AlphaPool(
            factors=factors,
            metadata={
                "symbols": list(universe.symbols),
                "source": universe.source,
                "execution": cfg.execution,
                "train_range": [int(train_start), int(train_end)],
                "val_range": [int(val_start), int(val_end)],
                "purge_bars": int(cfg.purge_bars),
                "seed": int(cfg.seed),
                "n_evaluated": len(archive),
                "n_validation_screened": int(n_validation_screened),
                "n_validation_survivors": len(survivors),
                "n_rejected_train_gate": int(n_rejected_train_gate),
                "n_rejected_dispersion": int(n_rejected_dispersion),
                "n_rejected_correlation": int(n_rejected_correlation),
                "n_rejected_validation": int(n_rejected_validation),
                "validation_prune": bool(cfg.validation_prune),
                "train_min_ic": float(cfg.train_min_ic),
                "train_min_net_sharpe": float(cfg.train_min_net_sharpe),
                "train_min_stability": float(cfg.train_min_stability),
                "validation_min_ic": float(cfg.validation_min_ic),
                "validation_min_net_sharpe": float(cfg.validation_min_net_sharpe),
                "validation_min_ic_t": float(cfg.validation_min_ic_t),
                "validation_min_sharpe_t": float(cfg.validation_min_sharpe_t),
                "signal_smooth_span": float(cfg.signal_smooth_span),
                "rebalance_band": float(cfg.rebalance_band),
            },
        )
        comp = causal_ema_panel(pool.composite_signal(panels), cfg.signal_smooth_span)
        pool.train_metrics = evaluate_alpha(
            comp, fwd_ret, train_start, train_end,
            fee_rate=cfg.fee_rate, slippage_rate=cfg.slippage_rate,
            long_only=cfg.long_only, bars_per_year=cfg.bars_per_year,
            short_borrow_rate=cfg.short_borrow_rate,
            rebalance_band=cfg.rebalance_band,
        )
        pool.val_metrics = evaluate_alpha(
            comp, fwd_ret, val_start, val_end,
            fee_rate=cfg.fee_rate, slippage_rate=cfg.slippage_rate,
            long_only=cfg.long_only, bars_per_year=cfg.bars_per_year,
            short_borrow_rate=cfg.short_borrow_rate,
            rebalance_band=cfg.rebalance_band,
        )
        pool.metadata["validation_passed"] = bool(
            pool.train_metrics is not None
            and pool.val_metrics is not None
            and pool.train_metrics.ic_mean >= cfg.train_min_ic
            and pool.train_metrics.net_sharpe >= cfg.train_min_net_sharpe
            and pool.train_metrics.stability >= cfg.train_min_stability
            and validation_metrics_pass(pool.val_metrics, cfg)
        )
        return pool
