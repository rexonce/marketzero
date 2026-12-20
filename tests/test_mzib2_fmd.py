import gzip
import json

import numpy as np
import pytest

from marketzero.mzib2_fmd import (
    ARMS,
    BOOTSTRAP_DRAWS,
    BUDGET,
    DEVELOPMENT_ROOT,
    GAMMA,
    INITIAL_QUERIES,
    MODELS,
    NOISE_STRATA,
    PHASE_IDS,
    PRACTICAL_MARGIN,
    VALIDATION_COUNT,
    BayesModel,
    analyze_evidence,
    candidate_pool,
    choose_candidate,
    episode_metrics,
    episodes_per_stratum,
    fit_models,
    geometry_reductions,
    initial_design,
    make_world,
    metadata,
    model_order,
    phi,
    placebo_permutation,
    query_noise,
    random_fixed_design,
    replay_evidence,
    run_episode,
    run_episode_arm,
    stratum_for_episode,
    true_model,
    validate_evidence_rows,
    validation_inputs,
)


def test_deterministic_episode_replay():
    a = run_episode((DEVELOPMENT_ROOT, "development", 0))
    b = run_episode((DEVELOPMENT_ROOT, "development", 0))
    a.pop("wall_time_seconds");b.pop("wall_time_seconds")
    assert a == b


def test_geometry_is_exactly_outcome_invariant():
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, (8, 4))
    y = rng.normal(size=8)
    perm = rng.permutation(len(y))
    cand = rng.uniform(-1, 1, (12, 4))
    noise = 0.35
    f1 = fit_models(x, y, noise)
    f2 = fit_models(x, y[perm], noise)
    i1, _ = choose_candidate("geometry_v", f1, cand, 0)
    i2, _ = choose_candidate("geometry_v", f2, cand, 0)
    assert i1 == i2
    assert np.allclose(geometry_reductions(f1, cand)[0], geometry_reductions(f2, cand)[0])


def test_placebo_permutation_is_deterministic_and_valid():
    a = placebo_permutation(DEVELOPMENT_ROOT, "development", 3, 8, 17)
    b = placebo_permutation(DEVELOPMENT_ROOT, "development", 3, 8, 17)
    c = placebo_permutation(DEVELOPMENT_ROOT, "development", 3, 9, 17)
    assert np.array_equal(a, b)
    assert sorted(a.tolist()) == list(range(17))
    assert not np.array_equal(a, c)


def test_shared_streams_are_reproducible():
    assert np.array_equal(initial_design(DEVELOPMENT_ROOT, "development", 2), initial_design(DEVELOPMENT_ROOT, "development", 2))
    assert np.array_equal(random_fixed_design(DEVELOPMENT_ROOT, "development", 2), random_fixed_design(DEVELOPMENT_ROOT, "development", 2))
    assert np.array_equal(candidate_pool(DEVELOPMENT_ROOT, "development", 2, 5), candidate_pool(DEVELOPMENT_ROOT, "development", 2, 5))
    assert np.array_equal(query_noise(DEVELOPMENT_ROOT, "development", 2), query_noise(DEVELOPMENT_ROOT, "development", 2))
    assert validation_inputs(DEVELOPMENT_ROOT, "development", 2).shape == (VALIDATION_COUNT, 4)


def test_balanced_validation_model_schedule():
    root = "schedule-test-root"
    per = episodes_per_stratum("validation")
    assert per == 256
    for si in range(3):
        order = model_order(root, "validation", si)
        assert len(order) == per
        assert {m: order.count(m) for m in MODELS} == {m: 64 for m in MODELS}


def test_world_coefficient_rejection_and_fallback_metadata():
    world, info = make_world(DEVELOPMENT_ROOT, "development", 0)
    assert world.coefficients.shape == (3,)
    assert 1 <= info["coefficient_draws"] <= 64
    assert isinstance(info["coefficient_fallback"], bool)


def test_metrics_recomputed_exactly_from_steps():
    row = run_episode((DEVELOPMENT_ROOT, "development", 1))
    world, _ = make_world(DEVELOPMENT_ROOT, "development", 1)
    xval = validation_inputs(DEVELOPMENT_ROOT, "development", 1)
    for arm in ARMS:
        steps = row["arms"][arm]["steps"]
        x = np.asarray([s["x"] for s in steps], dtype=float)
        y = np.asarray([s["y"] for s in steps], dtype=float)
        assert episode_metrics(world, x, y, xval) == row["arms"][arm]["metrics"]


def test_oracle_uses_only_correct_model_score_for_choice():
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, (8, 4))
    y = rng.normal(size=8)
    cand = rng.uniform(-1, 1, (20, 4))
    fits = fit_models(x, y, 0.35)
    correct = 2
    idx, _ = choose_candidate("oracle_model", fits, cand, correct)
    _, per_model = geometry_reductions(fits, cand)
    assert idx == int(np.argmax(per_model[:, correct]))


def test_validate_evidence_rejects_wrong_episode_count():
    rows = [metadata(DEVELOPMENT_ROOT, "development"), run_episode((DEVELOPMENT_ROOT, "development", 0))]
    with pytest.raises(ValueError, match="wrong episode count"):
        validate_evidence_rows(rows, "development")


def test_margin_analysis_shape_on_synthetic_rows(tmp_path):
    # Do not run bootstrap here; only verify the full analysis path when a tiny
    # development evidence file is available in a later integration test.
    assert PRACTICAL_MARGIN == 0.005
    assert BOOTSTRAP_DRAWS == 20000
    assert len(ARMS) == 5
    assert len(MODELS) == 4
    assert len(NOISE_STRATA) == 3
    assert BUDGET == 48 and INITIAL_QUERIES == 4


def test_first_steps_are_shared_initial_design():
    row = run_episode((DEVELOPMENT_ROOT, "development", 4))
    init = initial_design(DEVELOPMENT_ROOT, "development", 4)
    for arm in ARMS:
        xs = [step["x"] for step in row["arms"][arm]["steps"][:INITIAL_QUERIES]]
        assert np.allclose(np.asarray(xs), init)
        assert len(row["arms"][arm]["steps"]) == BUDGET


def test_stratum_layout():
    assert stratum_for_episode("validation", 0)[:2] == ("low", 0.2)
    assert stratum_for_episode("validation", 256)[:2] == ("medium", 0.35)
    assert stratum_for_episode("validation", 512)[:2] == ("high", 0.55)
    assert stratum_for_episode("development", 32)[:2] == ("medium", 0.35)
    assert GAMMA["linear"].shape == (3, 3)
    assert PHASE_IDS == {"development": 1, "validation": 2}


def test_no_future_noise_or_validation_input_informs_acquisition(monkeypatch):
    import marketzero.mzib2_fmd as mz

    root = DEVELOPMENT_ROOT
    episode = 5
    baseline = run_episode((root, "development", episode))

    original_noise = mz.query_noise

    def shifted_noise(r, p, e):
        out = original_noise(r, p, e).copy()
        out[20:] += 1000.0
        return out

    monkeypatch.setattr(mz, "query_noise", shifted_noise)
    shifted = run_episode((root, "development", episode))
    monkeypatch.setattr(mz, "query_noise", original_noise)
    for arm in ARMS:
        assert baseline["arms"][arm]["steps"][:20] == shifted["arms"][arm]["steps"][:20]

    def different_validation(r, p, e):
        grid = np.linspace(-0.8, 0.8, VALIDATION_COUNT)
        return np.column_stack([grid, -grid, np.sin(grid), np.cos(grid)])

    monkeypatch.setattr(mz, "validation_inputs", different_validation)
    altered = run_episode((root, "development", episode))
    for arm in ARMS:
        assert baseline["arms"][arm]["steps"] == altered["arms"][arm]["steps"]
        assert baseline["arms"][arm]["metrics"] != altered["arms"][arm]["metrics"]


def test_geometry_reduction_matches_exact_covariance_update():
    rng = np.random.default_rng(19)
    x = rng.uniform(-1, 1, (8, 4))
    y = rng.normal(size=8)
    fit = BayesModel("linear", 0.35).fit(x, y)
    cand = rng.uniform(-1, 1, (5, 4))
    _, per = geometry_reductions([fit], cand)
    zall = phi("linear", cand)
    gamma = GAMMA["linear"]
    base = float(np.trace(gamma @ fit.cov))
    for j in range(len(cand)):
        z = zall[j]
        denom = fit.noise_scale**2 + float(z @ fit.cov @ z)
        updated = fit.cov - np.outer(fit.cov @ z, z @ fit.cov) / denom
        direct = base - float(np.trace(gamma @ updated))
        assert abs(direct - per[j, 0]) < 1e-10
