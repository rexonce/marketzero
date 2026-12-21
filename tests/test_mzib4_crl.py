import copy
import gzip

import numpy as np
import pytest

from marketzero import mzib4_crl as mz


def small_episodes(monkeypatch, episodes=8):
    monkeypatch.setattr(mz, "EPISODES_PER_PROGRAM", episodes)
    schedule = mz.regime_schedule(mz.DEVELOPMENT_ROOT, "development")
    return [mz.run_episode((mz.DEVELOPMENT_ROOT, "development", 0, e, schedule[0])) for e in range(episodes)]


def meta_rows(rows):
    return [r for r in rows if r["controller"] == "meta_epsilon"]


def test_regime_schedule_is_balanced_and_persistent():
    schedule = mz.regime_schedule(mz.DEVELOPMENT_ROOT, "development")
    assert len(schedule) == mz.DEVELOPMENT_PROGRAMS
    assert {r: schedule.count(r) for r in mz.REGIMES} == {r: mz.DEVELOPMENT_PROGRAMS // 4 for r in mz.REGIMES}


def test_model_order_is_exactly_balanced():
    order = mz.model_order(mz.DEVELOPMENT_ROOT, "development", 0)
    assert len(order) == mz.EPISODES_PER_PROGRAM
    assert {m: order.count(m) for m in mz.MODELS} == {m: mz.EPISODES_PER_PROGRAM // 4 for m in mz.MODELS}


def test_stream_roles_are_independent():
    a = mz.stream_seed("root", "development", 0, 0, "query_noise")
    assert a != mz.stream_seed("root", "development", 0, 1, "query_noise")
    assert a != mz.stream_seed("root", "development", 0, 0, "feedback_noise")
    assert a != mz.stream_seed("root", "validation", 0, 0, "query_noise")


def test_heavytail_transform_is_symmetric_and_gaussian_is_unchanged():
    for z in (-2.0, -0.4, 0.7, 2.0):
        assert mz.transform_noise("correct_gaussian", z) == z
        assert mz.transform_noise("heavytail_noise", z) == -mz.transform_noise("heavytail_noise", -z)
    assert abs(mz.transform_noise("heavytail_noise", 2.0)) > abs(mz.transform_noise("heavytail_noise", 1.0))


def test_power_zero_is_outcome_independent_geometry():
    weights = np.array([0.9, 0.05, 0.03, 0.02])
    assert np.allclose(mz.power_weights(weights, 0.0), np.full(4, 0.25))
    assert np.allclose(mz.power_weights(weights, 1.0), weights)
    assert mz.power_weights(weights, 2.0)[0] > weights[0]


@pytest.mark.parametrize("regime", mz.REGIMES)
def test_episode_metrics_and_rewards_are_finite(regime):
    world, _ = mz.make_world(mz.DEVELOPMENT_ROOT, "development", 0, 0, regime)
    row = mz.run_episode((mz.DEVELOPMENT_ROOT, "development", 0, 0, regime))
    assert row["regime"] == regime
    for policy in row["policies"].values():
        assert np.isfinite(policy["error"])
        assert np.isfinite(policy["reward"])
        assert policy["x_digest"] != policy["y_digest"]


def test_controller_does_not_use_noiseless_errors(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes)))
    altered = copy.deepcopy(episodes)
    for ep in altered:
        for policy in ep["policies"].values():
            policy["error"] += 1000.0
    changed = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, altered))
    assert [(r["label"], r["semantic_policy"], r["reward"], r["explored"]) for r in baseline] == [(r["label"], r["semantic_policy"], r["reward"], r["explored"]) for r in changed]


def test_controller_does_not_use_unchosen_rewards(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline_rows = mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes))
    baseline = meta_rows(baseline_rows)
    altered = copy.deepcopy(episodes)
    for ep, mrow in zip(altered, baseline):
        chosen = mrow["semantic_policy"]
        for name, policy in ep["policies"].items():
            if name != chosen:
                policy["reward"] += 1000.0
    changed = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, altered))
    assert [(r["label"], r["semantic_policy"], r["reward"], r["explored"]) for r in baseline] == [(r["label"], r["semantic_policy"], r["reward"], r["explored"]) for r in changed]


def test_controller_uses_previously_chosen_reward(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes)))
    altered = copy.deepcopy(episodes)
    chosen = baseline[0]["semantic_policy"]
    altered[0]["policies"][chosen]["reward"] -= 1000.0
    changed = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, altered))
    assert changed[0]["reward"] != baseline[0]["reward"]


def test_controller_memory_resets_at_program_boundary(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    rows = mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, episodes)
    first = [r for r in rows if r["controller"] == "meta_epsilon"][:4]
    assert [r["label"] for r in first] == [0, 1, 2, 3]
    assert all(not r["explored"] for r in first)


def test_regime_changes_heavytail_outcome_but_not_base_signal():
    world_a, _ = mz.make_world(mz.DEVELOPMENT_ROOT, "development", 0, 0, "correct_gaussian")
    world_b = mz.CRLWorld(world_a.base_model, world_a.coefficients, world_a.noise_scale, "heavytail_noise")
    x = np.array([0.1, -0.2, 0.3, -0.4])
    assert world_a.signal(x) == pytest.approx(world_b.signal(x))
    assert world_a.observe(x, 2.0) != pytest.approx(world_b.observe(x, 2.0))


def test_misspecified_mean_adds_out_of_library_component():
    world_a, _ = mz.make_world(mz.DEVELOPMENT_ROOT, "development", 0, 0, "correct_gaussian")
    world_b = mz.CRLWorld(world_a.base_model, world_a.coefficients, world_a.noise_scale, "misspecified_mean")
    x = np.array([0.2, -0.1, 0.3, 0.4])
    expected = world_a.signal(x) + 0.65 * (x[0] ** 2 - 1 / 3) + 0.45 * np.sin(2 * np.pi * x[2]) * x[3]
    assert world_b.signal(x) == pytest.approx(expected)


def test_small_evidence_generation_validation_and_exact_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(mz, "DEVELOPMENT_PROGRAMS", 4)
    monkeypatch.setattr(mz, "EPISODES_PER_PROGRAM", 8)
    monkeypatch.setattr(mz, "FINAL_QUARTER_START", 6)
    out = tmp_path / "small_evidence.jsonl.gz"
    info = mz.generate_evidence(mz.DEVELOPMENT_ROOT, "development", str(out), workers=2)
    assert info["episode_rows"] == 32
    rows = mz.read_evidence(str(out))
    assert mz.validate_evidence(rows, "development")
    replay = mz.replay_evidence(mz.DEVELOPMENT_ROOT, "development", str(out), workers=2)
    assert replay["episodes_exact"]
    assert replay["controllers_exact"]
    assert replay["episode_mismatches"] == 0
    assert replay["controller_mismatches"] == 0
    analysis = mz.analyze_evidence(str(out), "development")
    assert "sweep_then_greedy_minus_meta" in analysis["secondary"]
    assert "selection_counts" in analysis["secondary"]
    assert "reward_error_alignment" in analysis["secondary"]
    assert analysis["secondary"]["episode_integrity"]["episode_rows_available"] is True

    corrupted = copy.deepcopy(rows)
    controller_row = next(r for r in corrupted if r.get("record_type") == "controller_step")
    controller_row["reward"] += 1.0
    bad = tmp_path / "small_corrupted_evidence.jsonl.gz"
    with gzip.open(bad, "wt", encoding="utf-8") as fh:
        for row in corrupted:
            fh.write(mz.canonical_json(row) + "\n")
    bad_replay = mz.replay_evidence(mz.DEVELOPMENT_ROOT, "development", str(bad), workers=2)
    assert not bad_replay["controllers_exact"]
    assert bad_replay["controller_mismatches"] > 0
    assert bad_replay["decision"] == "INVALID"


def test_label_permutation_maps_labels_to_semantic_powers(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    rows = mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, episodes)
    perm = mz.label_permutation(mz.DEVELOPMENT_ROOT, "development", 0)
    names = list(mz.POWER_NAMES.values())
    for row in meta_rows(rows)[:4]:
        assert row["semantic_policy"] == names[int(perm[int(row["label"])])]


def test_controller_does_not_use_regime_labels(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes)))
    altered = copy.deepcopy(episodes)
    for ep in altered:
        ep["regime"] = "corrupted_regime_label"
    changed = meta_rows(mz.simulate_program_controllers(mz.DEVELOPMENT_ROOT, "development", 0, altered))
    assert [(r["label"], r["semantic_policy"], r["reward"], r["explored"]) for r in baseline] == [(r["label"], r["semantic_policy"], r["reward"], r["explored"]) for r in changed]


def test_validation_inputs_do_not_affect_acquisition_or_feedback(monkeypatch):
    regime = mz.regime_schedule(mz.DEVELOPMENT_ROOT, "development")[0]
    world, _ = mz.make_world(mz.DEVELOPMENT_ROOT, "development", 0, 0, regime)
    baseline = mz.run_episode_power(mz.DEVELOPMENT_ROOT, "development", 0, 0, 1.0, world)
    original = mz.validation_inputs
    monkeypatch.setattr(mz, "validation_inputs", lambda *args: original(*args) + 0.01)
    shifted = mz.run_episode_power(mz.DEVELOPMENT_ROOT, "development", 0, 0, 1.0, world)
    assert baseline["x_digest"] == shifted["x_digest"]
    assert baseline["y_digest"] == shifted["y_digest"]
    assert baseline["acquisition_digest"] == shifted["acquisition_digest"]
    assert baseline["reward"] == pytest.approx(shifted["reward"])
    assert baseline["error"] != pytest.approx(shifted["error"])


def test_feedback_inputs_do_not_affect_acquisition_or_noiseless_error(monkeypatch):
    regime = mz.regime_schedule(mz.DEVELOPMENT_ROOT, "development")[0]
    world, _ = mz.make_world(mz.DEVELOPMENT_ROOT, "development", 0, 0, regime)
    baseline = mz.run_episode_power(mz.DEVELOPMENT_ROOT, "development", 0, 0, 1.0, world)
    original = mz.feedback_inputs
    monkeypatch.setattr(mz, "feedback_inputs", lambda *args: original(*args) + 0.01)
    shifted = mz.run_episode_power(mz.DEVELOPMENT_ROOT, "development", 0, 0, 1.0, world)
    assert baseline["x_digest"] == shifted["x_digest"]
    assert baseline["y_digest"] == shifted["y_digest"]
    assert baseline["acquisition_digest"] == shifted["acquisition_digest"]
    assert baseline["error"] == pytest.approx(shifted["error"])
    assert baseline["reward"] != pytest.approx(shifted["reward"])


def test_reward_alignment_counts_tied_top_reward_as_agreement():
    rows = []
    errors = [0.07, 0.08, 0.046727728588449424, 0.04672772858844936]
    rewards = [-0.8, -0.7, -0.3, -0.3]
    for controller, error, reward in zip(["fixed_p0", "fixed_p05", "fixed_p1", "fixed_p2"], errors, rewards):
        rows.append({"controller": controller, "program": 0, "episode": 0, "regime": "correct_gaussian", "error": error, "reward": reward})
    alignment = mz.reward_error_alignment_diagnostics(rows)
    assert alignment["all_episodes"]["correct_gaussian"]["best_error_is_best_reward_rate"] == 1.0


def test_missing_validation_scale_is_counted_without_nan_digest_failure():
    diagnostic = mz.episode_integrity_diagnostics([
        {"coefficient_fallback": False, "coefficient_draws": 1, "policies": {"p1": {"error": 1.0, "reward": -1.0}}}
    ])
    assert diagnostic["nonfinite_policy_metrics"] == 1
    assert diagnostic["min_validation_signal_scale"] is None
    mz.canonical_json(diagnostic)
