"""Phase 4: Combinatorial Purged Cross-Validation (CPCV), Probability of
Backtest Overfitting (PBO), and Institutional Promotion Gate.

References:
  - Lopez de Prado (2018), Advances in Financial Machine Learning, Ch. 11 & 12
  - Bailey, Borwein, Lopez de Prado, Zhu (2017), The Probability of Backtest
    Overfitting (Journal of Computational Finance)

Design contract:
  - Every CPCV split purges `purge` bars immediately preceding each test block
    (eliminating overlapping forward-return labels) and embargoes `embargo` bars
    immediately following each test block (eliminating serial-correlation bleed).
  - PBO measures how frequently the in-sample optimal configuration underperforms
    the out-of-sample median across all C(S, k) combinatorial splits.
  - The Institutional Promotion Gate aggregates OOS Sharpe, MaxDD, worst-regime
    MaxDD, Deflated Sharpe Ratio (DSR), PBO, and multi-seed consistency into an
    auditable PASS / REJECT verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from . import metrics as M
from .dsr import deflated_sharpe
from .regime import regime_report


@dataclass(frozen=True)
class CPCVSplit:
    """One combinatorial purged train/test split."""
    split_id: int
    test_groups: tuple[int, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    test_block_slices: tuple[tuple[int, int, int], ...]  # (group_id, start, end)


def cpcv_splits(
    n_bars: int,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge: int = 5,
    embargo: int = 5,
) -> list[CPCVSplit]:
    """Generate all C(n_groups, k_test_groups) purged & embargoed splits."""
    if n_groups < 2 or not (1 <= k_test_groups < n_groups):
        raise ValueError(f"invalid CPCV params: n_groups={n_groups}, k_test_groups={k_test_groups}")
    if n_bars < n_groups * 4:
        raise ValueError(f"n_bars={n_bars} too short for n_groups={n_groups}")

    edges = np.linspace(0, n_bars, n_groups + 1, dtype=int)
    blocks = [(int(edges[g]), int(edges[g + 1])) for g in range(n_groups)]

    splits: list[CPCVSplit] = []
    for sid, test_gs in enumerate(combinations(range(n_groups), k_test_groups)):
        test_mask = np.zeros(n_bars, dtype=bool)
        excl_mask = np.zeros(n_bars, dtype=bool)
        block_slices: list[tuple[int, int, int]] = []
        for g in test_gs:
            lo, hi = blocks[g]
            test_mask[lo:hi] = True
            block_slices.append((g, lo, hi))
            p_lo = max(0, lo - max(0, purge))
            e_hi = min(n_bars, hi + max(0, embargo))
            excl_mask[p_lo:e_hi] = True
        train_idx = np.flatnonzero(~excl_mask)
        test_idx = np.flatnonzero(test_mask)
        splits.append(
            CPCVSplit(
                split_id=sid,
                test_groups=test_gs,
                train_indices=train_idx,
                test_indices=test_idx,
                test_block_slices=tuple(block_slices),
            )
        )
    return splits


def reconstruct_cpcv_paths(
    split_block_returns: dict[tuple[int, int], np.ndarray],
    n_groups: int = 6,
    k_test_groups: int = 2,
) -> list[np.ndarray]:
    """Assemble full non-overlapping OOS backtest paths from CPCV test blocks.

    `split_block_returns` maps `(split_id, group_id) -> 1D array of OOS bar
    returns for that group in that split. Each group appears in exactly
    phi = C(n_groups - 1, k_test_groups - 1) splits, producing phi complete
    chronological OOS return paths spanning all n_groups.
    """
    by_group: dict[int, list[np.ndarray]] = {g: [] for g in range(n_groups)}
    for (_sid, g), arr in sorted(split_block_returns.items()):
        if g in by_group:
            by_group[g].append(np.asarray(arr, dtype=np.float64))

    counts = {len(v) for v in by_group.values()}
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f"incomplete CPCV block coverage across groups: { {g: len(v) for g, v in by_group.items()} }")
    n_paths = next(iter(counts))
    paths: list[np.ndarray] = []
    for p in range(n_paths):
        paths.append(np.concatenate([by_group[g][p] for g in range(n_groups)]))
    return paths


def compute_pbo(
    train_scores: np.ndarray,
    test_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute Probability of Backtest Overfitting (PBO) from IS/OOS score matrices.

    Parameters
    ----------
    train_scores : (M_splits, N_strategies)
        In-sample metric (higher is better, e.g. net Sharpe) per split & strategy.
    test_scores : (M_splits, N_strategies)
        Out-of-sample metric for the same splits & strategies.
    """
    tr = np.asarray(train_scores, dtype=np.float64)
    te = np.asarray(test_scores, dtype=np.float64)
    if tr.ndim != 2 or tr.shape != te.shape:
        raise ValueError(f"train_scores {tr.shape} and test_scores {te.shape} must match and be 2D")
    M_splits, N_strat = tr.shape
    if M_splits < 1 or N_strat < 2:
        raise ValueError("compute_pbo requires at least 1 split and 2 candidate strategies")

    logits = np.zeros(M_splits, dtype=np.float64)
    oos_winners = np.zeros(M_splits, dtype=np.float64)
    is_winners = np.zeros(M_splits, dtype=np.float64)
    rel_ranks = np.zeros(M_splits, dtype=np.float64)

    for s in range(M_splits):
        best_i = int(np.argmax(tr[s]))
        is_w = float(tr[s, best_i])
        oos_w = float(te[s, best_i])
        is_winners[s] = is_w
        oos_winners[s] = oos_w

        # Average-tie relative rank strictly inside (0, 1) so logit is always finite
        less = float(np.sum(te[s] < oos_w))
        equal = float(np.sum(te[s] == oos_w))
        rank_pos = less + 0.5 * (equal + 1.0)     # in [1, N]
        w_bar = rank_pos / (N_strat + 1.0)        # in (0, 1), 0.5 = exact median
        rel_ranks[s] = w_bar
        logits[s] = float(np.log(w_bar / (1.0 - w_bar)))

    pbo = float(np.mean(logits < 0.0))
    prob_loss = float(np.mean(oos_winners < 0.0))

    # Degradation slope: regress OOS winner performance on IS winner performance
    if M_splits >= 2 and np.std(is_winners) > 1e-12:
        slope = float(np.cov(is_winners, oos_winners, ddof=0)[0, 1] / np.var(is_winners))
    else:
        slope = 0.0

    return {
        "pbo": round(pbo, 4),
        "mean_logit": round(float(np.mean(logits)), 4),
        "median_logit": round(float(np.median(logits)), 4),
        "prob_oos_loss": round(prob_loss, 4),
        "mean_is_winner": round(float(np.mean(is_winners)), 4),
        "mean_oos_winner": round(float(np.mean(oos_winners)), 4),
        "median_oos_winner": round(float(np.median(oos_winners)), 4),
        "degradation_slope": round(slope, 4),
        "n_splits": int(M_splits),
        "n_strategies": int(N_strat),
        "logits": [round(float(x), 4) for x in logits],
    }


def evaluate_strategy_matrix_cpcv(
    returns_matrix: np.ndarray,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge: int = 5,
    embargo: int = 5,
    periods: int = 252,
) -> dict[str, Any]:
    """Run CSCV / CPCV over a (T, N_strategies) panel of net bar log-returns.

    Returns exact PBO statistics plus reconstructed OOS backtest path Sharpes
    for the in-sample-selected strategy on every combinatorial split.

    Important limitation: this evaluates selection among already-fixed return
    streams. It does NOT re-run alpha discovery or RL training inside each CPCV
    training fold, so it is a useful stability diagnostic but not a complete
    measure of pipeline-level backtest overfitting.
    """
    R = np.asarray(returns_matrix, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError(f"returns_matrix must be 2D (T, N_strategies), got {R.shape}")
    T, N = R.shape
    splits = cpcv_splits(T, n_groups=n_groups, k_test_groups=k_test_groups,
                         purge=purge, embargo=embargo)
    tr_sr = np.zeros((len(splits), N), dtype=np.float64)
    te_sr = np.zeros((len(splits), N), dtype=np.float64)
    winner_blocks: dict[tuple[int, int], np.ndarray] = {}

    for sp in splits:
        for m in range(N):
            tr_sr[sp.split_id, m] = M.sharpe(R[sp.train_indices, m], periods=periods)
            te_sr[sp.split_id, m] = M.sharpe(R[sp.test_indices, m], periods=periods)
        best_m = int(np.argmax(tr_sr[sp.split_id]))
        for g, lo, hi in sp.test_block_slices:
            winner_blocks[(sp.split_id, g)] = R[lo:hi, best_m]

    pbo_stats = compute_pbo(tr_sr, te_sr)
    paths = reconstruct_cpcv_paths(winner_blocks, n_groups=n_groups,
                                   k_test_groups=k_test_groups)
    path_sharpes = [round(M.sharpe(p, periods=periods), 3) for p in paths]
    path_mdds = [round(M.max_drawdown(p), 4) for p in paths]

    return {
        **pbo_stats,
        "n_paths": len(paths),
        "path_sharpes": path_sharpes,
        "path_sharpe_mean": round(float(np.mean(path_sharpes)), 3),
        "path_sharpe_min": round(float(np.min(path_sharpes)), 3),
        "path_max_dd_worst": round(float(np.max(path_mdds)), 4),
    }


@dataclass
class PromotionThresholds:
    """Institutional gate thresholds (Blueprint §11 + Phase 4 standards)."""
    min_oos_sharpe: float = 0.50
    max_oos_drawdown: float = 0.20
    max_regime_drawdown: float = 0.25
    min_dsr: float = 0.50
    max_pbo: float = 0.35
    min_calmar: float = 0.25
    min_seed_positive_frac: float = 0.66


@dataclass
class PromotionReport:
    verdict: str                    # "PASS_TO_PAPER" | "REJECT_RESEARCH_ONLY"
    passed: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    regimes: dict[str, Any] = field(default_factory=dict)
    dsr: dict[str, Any] = field(default_factory=dict)
    cpcv: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "checks": self.checks,
            "summary": self.summary,
            "regimes": self.regimes,
            "dsr": self.dsr,
            "cpcv": self.cpcv,
        }


def evaluate_promotion_gate(
    oos_returns: np.ndarray,
    benchmark_mu: np.ndarray,
    n_trials: int = 1,
    periods: int = 252,
    positions: np.ndarray | None = None,
    cpcv_result: dict[str, Any] | None = None,
    seed_sharpes: list[float] | None = None,
    thresholds: PromotionThresholds | None = None,
) -> PromotionReport:
    """Audit an out-of-sample return stream against institutional promotion rules."""
    th = thresholds or PromotionThresholds()
    r = np.asarray(oos_returns, dtype=np.float64)
    b = np.asarray(benchmark_mu, dtype=np.float64)
    n = min(len(r), len(b))
    r, b = r[:n], b[:n]
    pos = positions[:n] if positions is not None else None

    stats = M.summary(r, periods=periods, positions=pos)
    dsr_res = deflated_sharpe(r, n_trials=max(1, n_trials), periods=periods)
    reg_win = min(200, max(20, n // 4))
    reg_res = regime_report(r, b, positions=pos, periods=periods, window=reg_win)

    checks: dict[str, dict[str, Any]] = {
        "oos_sharpe": {
            "value": stats["sharpe"],
            "threshold": f">= {th.min_oos_sharpe}",
            "passed": stats["sharpe"] >= th.min_oos_sharpe,
        },
        "oos_max_drawdown": {
            "value": stats["max_drawdown"],
            "threshold": f"<= {th.max_oos_drawdown:.0%}",
            "passed": stats["max_drawdown"] <= th.max_oos_drawdown,
        },
        "oos_calmar": {
            "value": stats["calmar"],
            "threshold": f">= {th.min_calmar}",
            "passed": stats["calmar"] >= th.min_calmar,
        },
        "regime_drawdowns": {
            "value": reg_res.get("fail_blocks", []),
            "threshold": f"all regimes DD <= {th.max_regime_drawdown:.0%}",
            "passed": bool(reg_res.get("passes_blueprint_rule", False)),
        },
        "deflated_sharpe": {
            "value": dsr_res["dsr"],
            "threshold": f">= {th.min_dsr}",
            "passed": dsr_res["dsr"] >= th.min_dsr,
        },
    }

    if cpcv_result is not None:
        checks["pbo"] = {
            "value": cpcv_result["pbo"],
            "threshold": f"<= {th.max_pbo}",
            "passed": cpcv_result["pbo"] <= th.max_pbo,
        }

    if seed_sharpes:
        pos_frac = float(np.mean([s > 0.0 for s in seed_sharpes]))
        med_sr = float(np.median(seed_sharpes))
        checks["multi_seed_stability"] = {
            "value": {"positive_frac": round(pos_frac, 3), "median_sharpe": round(med_sr, 3),
                      "seeds": [round(float(s), 3) for s in seed_sharpes]},
            "threshold": f"positive_frac >= {th.min_seed_positive_frac:.0%} and median > 0",
            "passed": (pos_frac >= th.min_seed_positive_frac) and (med_sr > 0.0),
        }

    all_passed = all(c["passed"] for c in checks.values())
    return PromotionReport(
        verdict="PASS_TO_PAPER" if all_passed else "REJECT_RESEARCH_ONLY",
        passed=all_passed,
        checks=checks,
        summary=stats,
        regimes=reg_res,
        dsr=dsr_res,
        cpcv=cpcv_result,
    )
