import numpy as np

from marketzero.mzib import (
    ActiveEvidenceAgent,
    FixedDiversityAgent,
    RandomUniformAgent,
    TARGET_NORMALIZED_RMSE,
    basis_matrix,
    basis_names,
    fit_ridge,
    generate_validation,
    make_world,
    normalized_rmse,
    run_episode,
    summarize_rows,
)


def test_basis_library_shape_and_regime_terms():
    x = np.array([[0.5, -0.25, 0.75, -1.0]])
    phi = basis_matrix(x)
    assert phi.shape == (1, len(basis_names()))
    assert "I[x0>0]*x1" in basis_names()
    assert len(basis_names()) == 35


def test_hidden_world_bounds_and_deterministic_signal():
    world = make_world("additive_sparse", 3)
    x = np.zeros(4)
    assert abs(world.observe(x, 0.0) - float(world.signal(x))) < 1e-12
    try:
        world.observe(np.array([2.0, 0.0, 0.0, 0.0]), 0.0)
    except ValueError as exc:
        assert "bounds" in str(exc)
    else:
        raise AssertionError("out-of-bounds query accepted")


def test_final_estimator_is_shared_across_agents():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (24, 4))
    y = rng.normal(size=24)
    for cls in (RandomUniformAgent, ActiveEvidenceAgent):
        agent = cls(1)
        assert isinstance(agent.finalize(x, y).model, type(fit_ridge(x, y)))


def test_fixed_diversity_sequence_is_prefilled_and_unique():
    agent = FixedDiversityAgent(5, budget=12)
    assert agent.sequence.shape == (12, 4)
    assert len({tuple(np.round(row, 12)) for row in agent.sequence}) == 12


def test_null_world_has_no_hidden_signal():
    world = make_world("null", 11)
    x = np.linspace(-1, 1, 20).reshape(5, 4)[:, :4]
    assert np.allclose(world.signal(x), np.full(5, world.coefficients[0]))


def test_run_episode_is_deterministic_and_budgeted():
    first = run_episode("additive_sparse", "random_uniform", 2, budget=12, validation_count=64)
    second = run_episode("additive_sparse", "random_uniform", 2, budget=12, validation_count=64)
    assert first["post_lock_normalized_rmse"] == second["post_lock_normalized_rmse"]
    assert len(first["audit_curve"]) == 12 - 6 + 1
    assert first["queries_to_target"] >= 6


def test_summary_contains_acceptance_and_pairwise_controls():
    rows = [
        {"family": "additive_sparse", "agent": "active_evidence", "seed": 1, "post_lock_normalized_rmse": 0.4, "queries_to_target": 10, "confidence": 0.8, "claimed_law": True},
        {"family": "additive_sparse", "agent": "random_uniform", "seed": 1, "post_lock_normalized_rmse": 0.6, "queries_to_target": 12, "confidence": 0.8, "claimed_law": True},
        {"family": "additive_sparse", "agent": "fixed_diversity", "seed": 1, "post_lock_normalized_rmse": 0.5, "queries_to_target": 11, "confidence": 0.8, "claimed_law": True},
        {"family": "null", "agent": "active_evidence", "seed": 1, "post_lock_normalized_rmse": 1.0, "queries_to_target": 13, "confidence": 0.0, "claimed_law": False},
        {"family": "null", "agent": "random_uniform", "seed": 1, "post_lock_normalized_rmse": 1.0, "queries_to_target": 13, "confidence": 0.0, "claimed_law": False},
        {"family": "null", "agent": "fixed_diversity", "seed": 1, "post_lock_normalized_rmse": 1.0, "queries_to_target": 13, "confidence": 0.0, "claimed_law": False},
    ]
    summary = summarize_rows(rows)
    assert "active_vs_random_uniform" in summary["paired"]
    assert summary["acceptance"]["at_least_24_unique_seeds"] is False
    assert summary["acceptance"]["all_pass"] is False
    assert TARGET_NORMALIZED_RMSE == 0.55


def test_validation_is_seed_deterministic_and_noisy():
    world = make_world("interaction_only", 9)
    x1, y1 = generate_validation(world, 16)
    x2, y2 = generate_validation(world, 16)
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)
    assert not np.allclose(y1, world.signal(x1))


def test_normalized_rmse_rejects_undersized_validation():
    import numpy as np
    import pytest

    from marketzero.mzib import normalized_rmse, fit_ridge

    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (8, 4))
    model = fit_ridge(x, rng.normal(size=8))
    with pytest.raises(ValueError, match="at least two"):
        normalized_rmse(model, x[:1], np.array([1.0]))
    with pytest.raises(ValueError, match="constant"):
        normalized_rmse(model, x[:2], np.array([1.0, 1.0]))


def test_benchmark_writer_refuses_to_overwrite_frozen_artifacts(tmp_path):
    import pytest

    from scripts.run_mzib_hidden_law import write_outputs

    rows = []
    summary = {"agents": {}, "paired": {}, "acceptance": {}, "families": {}}
    write_outputs(rows, summary, tmp_path, "frozen")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_outputs(rows, summary, tmp_path, "frozen")


def test_hybrid_agent_starts_with_fixed_diversity_sequence():
    import numpy as np

    from marketzero.mzib import FixedDiversityAgent, HybridDiversityActiveAgent

    hybrid = HybridDiversityActiveAgent(4, budget=20)
    diversity = FixedDiversityAgent(4, budget=20)
    x_hist = np.empty((0, 4))
    y_hist = np.array([])
    first = hybrid.choose(x_hist, y_hist)
    assert np.array_equal(first, diversity.sequence[0])


def test_hybrid_summary_uses_frozen_comparisons():
    rows = []
    for agent, score, queries in (("hybrid_diversity_active", 0.3, 8), ("active_evidence", 0.4, 10), ("fixed_diversity", 0.35, 9)):
        for family in ("additive_sparse", "null"):
            rows.append({
                "family": family, "agent": agent, "seed": 24,
                "post_lock_normalized_rmse": score if family != "null" else 1.0,
                "post_lock_prediction_score": 1.0 - score if family != "null" else 0.0,
                "queries_to_target": queries, "confidence": 0.7 if family != "null" else 0.0,
                "claimed_law": family != "null",
            })
    from marketzero.mzib import summarize_hybrid_rows
    out = summarize_hybrid_rows(rows)
    assert "hybrid_vs_fixed_diversity" in out["paired"]
    assert out["acceptance"]["at_least_24_unique_seeds"] is False
    assert "hybrid_beats_diversity_mean_nrmse" in out["acceptance"]
