import gzip
import json

import numpy as np
import pytest

from marketzero.mzib3_pg import (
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
    donor_query_noise,
    make_donor_world,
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
    i1, _ = choose_candidate("fixed_geometry", f1, cand, 0)
    i2, _ = choose_candidate("fixed_geometry", f2, cand, 0)
    assert i1 == i2
    assert np.allclose(geometry_reductions(f1, cand)[0], geometry_reductions(f2, cand)[0])


def test_donor_noise_and_donor_world_are_deterministic():
    a = donor_query_noise(DEVELOPMENT_ROOT, "development", 3)
    b = donor_query_noise(DEVELOPMENT_ROOT, "development", 3)
    c = donor_query_noise(DEVELOPMENT_ROOT, "development", 4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    target, _ = make_world(DEVELOPMENT_ROOT, "development", 3)
    donor, info = make_donor_world(DEVELOPMENT_ROOT, "development", 3)
    assert donor.model == target.model
    assert donor.noise_scale == target.noise_scale
    assert 1 <= info["donor_coefficient_draws"] <= 64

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
    meta = metadata(DEVELOPMENT_ROOT, "development")
    meta["openblas_architecture"] = "Nehalem"
    meta["openblas_num_threads"] = 1
    meta["openblas_backend_count"] = 1
    rows = [meta, run_episode((DEVELOPMENT_ROOT, "development", 0))]
    with pytest.raises(ValueError, match="wrong episode count"):
        validate_evidence_rows(rows, "development")


def test_margin_analysis_shape_on_synthetic_rows(tmp_path):
    # Do not run bootstrap here; only verify the full analysis path when a tiny
    # development evidence file is available in a later integration test.
    assert PRACTICAL_MARGIN == 0.005
    assert BOOTSTRAP_DRAWS == 20000
    assert len(ARMS) == 6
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
    import marketzero.mzib3_pg as mz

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


def test_model_order_commitment_uses_stratum_index():
    from marketzero.mzib3_pg import stream_commitment
    row = run_episode((DEVELOPMENT_ROOT, "development", 40))
    stratum_index = 40 // episodes_per_stratum("development")
    assert row["stream_commitments"]["model_order"] == stream_commitment(DEVELOPMENT_ROOT, "development", stratum_index, "model_order", 0)


def test_posterior_geometry_weighting_and_disagreement_score():
    rng = np.random.default_rng(23)
    x = rng.uniform(-1, 1, (10, 4))
    y = rng.normal(size=10)
    cand = rng.uniform(-1, 1, (20, 4))
    fits = fit_models(x, y, 0.35)
    idx_pg, info_pg = choose_candidate("posterior_geometry", fits, cand, None)
    _, per = geometry_reductions(fits, cand)
    from marketzero.mzib3_pg import posterior_weights, posterior_predictive
    weights = posterior_weights(fits)
    expected_pg = per @ weights
    assert idx_pg == int(np.argmax(expected_pg))
    idx_pd, info_pd = choose_candidate("posterior_disagreement", fits, cand, None)
    _, preds = posterior_predictive(fits, cand)
    mean = preds @ weights
    disagreement = np.sum((preds - mean[:, None]) ** 2 * weights, axis=1)
    assert idx_pd == int(np.argmax(disagreement + 0.15 * expected_pg))
    assert abs(info_pg["posterior_geometry_score"] - expected_pg[idx_pg]) < 1e-12
    assert abs(info_pd["disagreement_score"] - disagreement[idx_pd]) < 1e-12


def test_ghost_selection_uses_donor_not_target_outcomes():
    row = run_episode((DEVELOPMENT_ROOT, "development", 2))
    steps = row["arms"]["ghost_posterior_geometry"]["steps"]
    assert all("acquisition_y" in step for step in steps)
    assert any(abs(step["acquisition_y"] - step["y"]) > 1e-12 for step in steps)
    x = np.asarray([step["x"] for step in steps], dtype=float)
    target_y = np.asarray([step["y"] for step in steps], dtype=float)
    donor_y = np.asarray([step["acquisition_y"] for step in steps], dtype=float)
    world, _ = make_world(DEVELOPMENT_ROOT, "development", 2)
    donor, _ = make_donor_world(DEVELOPMENT_ROOT, "development", 2)
    noise = query_noise(DEVELOPMENT_ROOT, "development", 2)
    donor_noise = donor_query_noise(DEVELOPMENT_ROOT, "development", 2)
    assert np.allclose(target_y, world.signal(x) + world.noise_scale * noise)
    assert np.allclose(donor_y, donor.signal(x) + donor.noise_scale * donor_noise)



def test_ghost_coordinates_are_independent_of_all_target_noise(monkeypatch):
    import marketzero.mzib3_pg as mz

    episode = 6
    baseline = run_episode((DEVELOPMENT_ROOT, "development", episode))
    original_noise = mz.query_noise

    def shifted_noise(r, p, e):
        return original_noise(r, p, e) + 1000.0

    monkeypatch.setattr(mz, "query_noise", shifted_noise)
    shifted = run_episode((DEVELOPMENT_ROOT, "development", episode))
    for key in ("x", "selected_index", "acquisition_y"):
        base = [step.get(key) for step in baseline["arms"]["ghost_posterior_geometry"]["steps"]]
        alt = [step.get(key) for step in shifted["arms"]["ghost_posterior_geometry"]["steps"]]
        assert base == alt
    assert baseline["arms"]["ghost_posterior_geometry"]["steps"][0]["y"] != shifted["arms"]["ghost_posterior_geometry"]["steps"][0]["y"]


def test_validate_evidence_rejects_unpinned_numerical_backend():
    meta = metadata(DEVELOPMENT_ROOT, "development")
    meta["openblas_architecture"] = "Sandybridge"
    meta["openblas_num_threads"] = 8
    rows = [meta]
    with pytest.raises(ValueError, match="numerical backend mismatch"):
        validate_evidence_rows(rows, "development")


def test_metadata_records_active_openblas_runtime():
    from marketzero.mzib3_pg import openblas_runtime_info

    meta = metadata(DEVELOPMENT_ROOT, "development")
    runtime = openblas_runtime_info()
    assert meta["openblas_architecture"] == runtime["architecture"]
    assert meta["openblas_num_threads"] == runtime["num_threads"]
    assert meta["openblas_backend_count"] == runtime["backend_count"]
