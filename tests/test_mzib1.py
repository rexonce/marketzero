import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from marketzero.mzib02 import CellContext, evaluate_episode, fixed_sequence, make_cell_worlds, run_fixed_path, target_query_noise
from marketzero.mzib1 import (
    CONTROLLERS,
    DEVELOPMENT_ROOT,
    EPISODES_PER_PROGRAM,
    FINAL_QUARTER_START,
    PRACTICAL_MARGIN,
    SEMANTIC_POLICIES,
    VALIDATION_PROGRAMS,
    EpisodeCounterfactual,
    MetaEpsilonController,
    SweepThenGreedyController,
    analyze_crpl,
    bytes_digest,
    counterfactual_records,
    epsilon_draws,
    evaluator_controller_streams,
    family_schedule,
    policy_metrics,
    policy_permutation,
    program_stream_seed,
    run_episode_counterfactual,
    serialize_crpl_evidence,
    simulate_controller,
    uniform_label_draw,
    validate_crpl_records,
    write_crpl_evidence,
)
from marketzero.mzib1 import InvalidEvidenceError


def fake_cf(errors):
    metrics = {}
    for policy, value in zip(SEMANTIC_POLICIES, errors):
        metrics[policy] = {
            "final_noisy_nrmse": float(value),
            "noiseless_normalized_rmse": float(value),
            "noiseless_unnormalized_rmse": float(value),
        }
    return EpisodeCounterfactual(0, 0, "additive_sparse", metrics, {p: f"x{p}" for p in SEMANTIC_POLICIES}, {p: f"y{p}" for p in SEMANTIC_POLICIES}, "v", {}, 0.0)


def test_program_streams_deterministic_and_separated():
    a = program_stream_seed(DEVELOPMENT_ROOT, "development", 0, "family_order", 0)
    assert a == program_stream_seed(DEVELOPMENT_ROOT, "development", 0, "family_order", 0)
    assert a != program_stream_seed(DEVELOPMENT_ROOT, "validation", 0, "family_order", 0)
    assert a != program_stream_seed("other", "development", 0, "family_order", 0)
    assert a != program_stream_seed(DEVELOPMENT_ROOT, "development", 1, "family_order", 0)
    assert a != program_stream_seed(DEVELOPMENT_ROOT, "development", 0, "policy_permutation", 0)
    assert a != program_stream_seed(DEVELOPMENT_ROOT, "development", 0, "family_order", 1)


def test_family_schedule_and_policy_permutation():
    schedule = family_schedule(DEVELOPMENT_ROOT, "development", 0)
    assert len(schedule) == EPISODES_PER_PROGRAM
    for i in range(0, EPISODES_PER_PROGRAM, 3):
        assert sorted(schedule[i:i + 3]) == sorted(["additive_sparse", "interaction_only", "regime_switch"])
    assert schedule != family_schedule(DEVELOPMENT_ROOT, "development", 1)
    assert sorted(policy_permutation(DEVELOPMENT_ROOT, "development", 0).tolist()) == [0, 1, 2]


def test_epsilon_stream_draws_constant_shape():
    u1, r1 = epsilon_draws(DEVELOPMENT_ROOT, "development", 0, 3)
    u2, r2 = epsilon_draws(DEVELOPMENT_ROOT, "development", 0, 3)
    assert (u1, r1) == (u2, r2)
    assert 0.0 <= u1 < 1.0
    assert r1 in {0, 1, 2}
    assert uniform_label_draw(DEVELOPMENT_ROOT, "development", 0, 0) in {0, 1, 2}


def test_meta_epsilon_initial_sweep_tiebreak_and_exploration():
    controller = MetaEpsilonController()
    assert controller.choose(0, None) == (0, False)
    controller.observe(0, -1.0)
    assert controller.choose(1, None) == (1, False)
    controller.observe(1, -1.0)
    assert controller.choose(2, None) == (2, False)
    controller.observe(2, -1.0)
    assert controller.choose(3, (0.5, 0)) == (0, False)
    controller.observe(0, 10.0)
    assert controller.choose(4, (0.5, 0)) == (0, False)
    controller.observe(0, -10.0)
    # label 0 mean is now 0; labels 1/2 are -1, so label 0 still wins.
    assert controller.choose(5, (0.5, 0)) == (0, False)
    assert controller.choose(6, (0.0, 2)) == (2, True)


def test_sweep_then_greedy_initial_sweep_and_no_exploration():
    controller = SweepThenGreedyController()
    assert controller.choose(0) == 0
    controller.observe(0, -1.0)
    assert controller.choose(1) == 1
    controller.observe(1, -2.0)
    assert controller.choose(2) == 2
    controller.observe(2, -3.0)
    assert controller.choose(3) == 0
    controller.observe(0, -10.0)
    assert controller.choose(4) == 1
    controller.observe(1, 5.0)
    assert controller.choose(5) == 1


def test_meta_controller_cannot_use_unchosen_rewards():
    perm = policy_permutation(DEVELOPMENT_ROOT, "development", 0)
    streams = evaluator_controller_streams(DEVELOPMENT_ROOT, "development", 0)
    errors = [[0.2 + 0.01 * policy + 0.0001 * ep for policy in range(3)] for ep in range(EPISODES_PER_PROGRAM)]
    cfs = []
    for ep, vals in enumerate(errors):
        row = fake_cf(vals)
        row.episode = ep
        cfs.append(row)
    before = simulate_controller("meta_epsilon", cfs, perm, "geometry_only", uniform_draws=streams["uniform"], epsilon_stream=streams["epsilon"])
    sample = next(row for row in before if row["episode"] >= 3 and row["semantic_policy"] != "hybrid_original")
    changed = []
    for ep, vals in enumerate(errors):
        row = fake_cf(vals)
        row.episode = ep
        changed.append(row)
    changed[sample["episode"]].metrics["hybrid_original"]["final_noisy_nrmse"] = -999.0
    after = simulate_controller("meta_epsilon", changed, perm, "geometry_only", uniform_draws=streams["uniform"], epsilon_stream=streams["epsilon"])
    assert before == after


def test_low_level_episode_deterministic_and_compact_records():
    schedule = family_schedule(DEVELOPMENT_ROOT, "development", 0)
    one = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0])
    two = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0])
    assert one.coordinate_digests == two.coordinate_digests
    assert one.outcome_digests == two.outcome_digests
    assert one.metrics == two.metrics
    rows = counterfactual_records(one)
    assert len(rows) == 3
    validate_crpl_records(rows)
    assert all(set(SEMANTIC_POLICIES) >= {row["semantic_policy"]} for row in rows)


def test_fast_policy_metrics_match_mzib02_final_metrics():
    context = CellContext(DEVELOPMENT_ROOT, "development", 0, "additive_sparse")
    world, _ = make_cell_worlds(context)
    fixed = fixed_sequence(context, 48)
    noise = target_query_noise(context, 48)
    path = run_fixed_path(world, context, fixed, noise, 48)
    fast = policy_metrics(world, path, context, validation_count=64)
    reference = evaluate_episode(world, path, context, validation_count=64, include_audit=False)
    assert fast["final_noisy_nrmse"] == pytest.approx(reference.final_noisy_nrmse, rel=0, abs=1e-15)
    assert fast["noiseless_normalized_rmse"] == pytest.approx(reference.noiseless_normalized_rmse, rel=0, abs=1e-15)
    assert fast["noiseless_unnormalized_rmse"] == pytest.approx(reference.noiseless_unnormalized_rmse, rel=0, abs=1e-15)


def test_validation_override_does_not_change_acquisition_paths():
    schedule = family_schedule(DEVELOPMENT_ROOT, "development", 0)
    full = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0], validation_count_override=64)
    assert full.coordinate_digests == run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0], validation_count_override=512).coordinate_digests


def synthetic_analysis_rows(effect):
    policy_rows = []
    controller_rows = []
    for program in range(VALIDATION_PROGRAMS):
        for episode in range(EPISODES_PER_PROGRAM):
            # geometry best, hybrid intermediate, fixed worst.
            vals = {"fixed_diversity": 0.030, "geometry_only": 0.010, "hybrid_original": 0.020}
            family = ["additive_sparse", "interaction_only", "regime_switch"][episode % 3]
            for policy, value in vals.items():
                policy_rows.append({"program": program, "episode": episode, "family": family, "semantic_policy": policy, "final_noisy_nrmse": value, "noiseless_normalized_rmse": value})
            for controller in CONTROLLERS:
                if controller == "uniform_random":
                    error = 0.020
                elif controller == "meta_epsilon":
                    error = 0.020 - (effect if episode >= FINAL_QUARTER_START else 0.0)
                elif controller == "sweep_then_greedy":
                    error = 0.020 - (effect if episode >= FINAL_QUARTER_START else 0.0)
                elif controller == "oracle_best_fixed":
                    error = 0.010
                else:
                    error = 0.030
                label = episode if controller in {"meta_epsilon", "sweep_then_greedy"} and episode < 3 else 0
                controller_rows.append({"controller": controller, "program": program, "episode": episode, "label": label, "semantic_policy": "geometry_only", "error": error})
    return policy_rows, controller_rows


def test_analysis_decision_rules_and_bootstrap_matrix():
    policy_rows, controller_rows = synthetic_analysis_rows(0.010)
    result = analyze_crpl(policy_rows, controller_rows, bootstrap_draws=128)
    assert result["decisions"]["primary_learning_advantage"] == "PASS"
    assert result["oracle_policy"] == "geometry_only"
    assert result["bootstrap"]["shape"] == [128, VALIDATION_PROGRAMS]
    assert result["contrasts"]["uniform_minus_meta_final_quarter"]["mean"] == pytest.approx(0.010)

    policy_rows, controller_rows = synthetic_analysis_rows(0.0)
    result = analyze_crpl(policy_rows, controller_rows, bootstrap_draws=128)
    assert result["decisions"]["primary_learning_advantage"] == "FAIL"
    assert result["contrasts"]["uniform_minus_meta_final_quarter"]["mean"] == pytest.approx(0.0)


def test_analysis_rejects_wrong_program_count_or_incomplete_rows():
    policy_rows, controller_rows = synthetic_analysis_rows(0.010)
    with pytest.raises(ValueError):
        analyze_crpl(policy_rows, controller_rows, programs=8, bootstrap_draws=8)
    with pytest.raises(InvalidEvidenceError):
        analyze_crpl(policy_rows[:-1], controller_rows, bootstrap_draws=8)


def test_crpl_serialization_deterministic_and_cap_fields(tmp_path):
    cf = fake_cf([0.3, 0.2, 0.1])
    records = counterfactual_records(cf)
    metadata = {"protocol_version": "x", "research_only": True}
    raw1, compressed1, info1 = serialize_crpl_evidence(records, metadata)
    raw2, compressed2, info2 = serialize_crpl_evidence(records, metadata)
    assert raw1 == raw2
    assert compressed1 == compressed2
    assert info1["raw_sha256"] == bytes_digest(raw1)
    assert info1["compressed_sha256"] == bytes_digest(compressed1)
    assert info1["within_validation_cap"] is True
    lines = gzip.decompress(compressed1).decode("utf-8").splitlines()
    assert json.loads(lines[0])["record_type"] == "metadata"
    assert len(lines) == 4


def test_duplicate_and_malformed_crpl_records_rejected():
    rows = counterfactual_records(fake_cf([0.3, 0.2, 0.1]))
    with pytest.raises(InvalidEvidenceError):
        validate_crpl_records(rows + [dict(rows[0])])
    bad = [dict(rows[0])]
    bad[0].pop("final_noisy_nrmse")
    with pytest.raises(InvalidEvidenceError):
        validate_crpl_records(bad)


def test_write_crpl_evidence_atomic_no_overwrite(tmp_path):
    rows = counterfactual_records(fake_cf([0.3, 0.2, 0.1]))
    path = tmp_path / "evidence.jsonl.gz"
    info = write_crpl_evidence(rows, path, {"research_only": True})
    assert path.exists()
    assert info["compressed_bytes"] == path.stat().st_size
    with pytest.raises(FileExistsError):
        write_crpl_evidence(rows, path, {"research_only": True})
    dangling = tmp_path / "dangling.jsonl.gz"
    dangling.symlink_to(tmp_path / "missing-target")
    with pytest.raises(FileExistsError):
        write_crpl_evidence(rows, dangling, {"research_only": True})
