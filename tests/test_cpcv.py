"""Tests for Phase 4 CPCV, PBO, and Institutional Promotion Gate."""
from __future__ import annotations

import numpy as np
import pytest

from marketzero.cpcv import (
    PromotionThresholds,
    compute_pbo,
    cpcv_splits,
    evaluate_promotion_gate,
    evaluate_strategy_matrix_cpcv,
    reconstruct_cpcv_paths,
)


def test_cpcv_splits_purge_and_embargo_invariants():
    n_bars = 600
    purge, embargo = 7, 5
    splits = cpcv_splits(n_bars, n_groups=6, k_test_groups=2, purge=purge, embargo=embargo)
    # C(6, 2) = 15 combinatorial splits
    assert len(splits) == 15

    for sp in splits:
        tr = set(sp.train_indices.tolist())
        te = set(sp.test_indices.tolist())
        # Strict disjointness
        assert tr.isdisjoint(te)
        # Every test block boundary must have purge before and embargo after excluded from train
        for _g, lo, hi in sp.test_block_slices:
            for idx in range(max(0, lo - purge), lo):
                assert idx not in tr, f"purge violated at idx={idx}"
            for idx in range(hi, min(n_bars, hi + embargo)):
                assert idx not in tr, f"embargo violated at idx={idx}"


def test_cpcv_path_reconstruction_covers_full_timeline():
    n_bars = 300
    splits = cpcv_splits(n_bars, n_groups=6, k_test_groups=2, purge=3, embargo=3)
    block_rets = {}
    for sp in splits:
        for g, lo, hi in sp.test_block_slices:
            block_rets[(sp.split_id, g)] = np.arange(lo, hi, dtype=np.float64)
    paths = reconstruct_cpcv_paths(block_rets, n_groups=6, k_test_groups=2)
    # phi = C(5, 1) = 5 complete backtest paths
    assert len(paths) == 5
    expected = np.arange(n_bars, dtype=np.float64)
    for p in paths:
        assert np.array_equal(p, expected)


def test_pbo_distinguishes_genuine_edge_from_overfit_noise():
    # Case 1: Genuine signal -- strategy 0 dominates both IS and OOS
    tr_good = np.array([[2.0, 0.2, -0.3, 0.1]] * 12)
    te_good = np.array([[1.6, 0.1, -0.2, 0.0]] * 12)
    res_good = compute_pbo(tr_good, te_good)
    assert res_good["pbo"] == 0.0
    assert res_good["mean_logit"] > 0.0

    # Case 2: Classic overfit -- IS winner collapses to bottom OOS
    tr_bad = np.array([[2.5, 0.3, 0.1, -0.2]] * 12)
    te_bad = np.array([[-1.2, 0.4, 0.2, 0.1]] * 12)
    res_bad = compute_pbo(tr_bad, te_bad)
    assert res_bad["pbo"] == 1.0
    assert res_bad["mean_logit"] < 0.0
    assert res_bad["prob_oos_loss"] == 1.0


def test_evaluate_strategy_matrix_cpcv_pure_noise_vs_planted_alpha():
    rng = np.random.default_rng(42)
    # Pure zero-mean noise across 12 strategies -> high PBO (selection overfits noise)
    noise = rng.normal(0.0, 0.01, size=(900, 12))
    res_noise = evaluate_strategy_matrix_cpcv(noise, n_groups=6, k_test_groups=2,
                                              purge=5, embargo=5, periods=252)
    assert res_noise["n_splits"] == 15
    assert res_noise["n_paths"] == 5
    assert res_noise["pbo"] >= 0.35

    # Planted genuine alpha in column 0 vs 11 noise columns -> low PBO, positive paths
    planted = rng.normal(0.0, 0.01, size=(900, 12))
    planted[:, 0] = rng.normal(0.0018, 0.008, size=900)
    res_alpha = evaluate_strategy_matrix_cpcv(planted, n_groups=6, k_test_groups=2,
                                              purge=5, embargo=5, periods=252)
    assert res_alpha["pbo"] <= 0.15
    assert res_alpha["path_sharpe_mean"] > 1.0


def test_promotion_gate_passes_clean_strategy_and_rejects_broken_one():
    rng = np.random.default_rng(7)
    bench = np.concatenate([
        rng.normal(0.001, 0.01, 200),
        rng.normal(-0.001, 0.01, 200),
        rng.normal(0.0, 0.01, 200),
    ])
    good = rng.normal(0.0012, 0.006, size=600)
    rep_good = evaluate_promotion_gate(
        good, bench, n_trials=2, periods=252,
        cpcv_result={"pbo": 0.10},
        seed_sharpes=[1.4, 1.1, 1.3],
    )
    assert rep_good.passed
    assert rep_good.verdict == "PASS_TO_PAPER"

    # Bad strategy: high PBO + negative Sharpe -> rejected
    bad = rng.normal(-0.0005, 0.015, size=600)
    rep_bad = evaluate_promotion_gate(
        bad, bench, n_trials=20, periods=252,
        cpcv_result={"pbo": 0.75},
        seed_sharpes=[-0.4, 0.1, -0.2],
        thresholds=PromotionThresholds(),
    )
    assert not rep_bad.passed
    assert rep_bad.verdict == "REJECT_RESEARCH_ONLY"
    assert not rep_bad.checks["pbo"]["passed"]
    assert not rep_bad.checks["multi_seed_stability"]["passed"]
