import copy
import gzip

import numpy as np
import pytest

from marketzero import mzib5_xpt as mz


def small_episodes(monkeypatch, episodes=8, phase="development", program=0):
    monkeypatch.setattr(mz, "EPISODES_PER_PROGRAM", episodes)
    schedule = mz.regime_schedule(mz.DEVELOPMENT_ROOT if phase == "development" else mz.TRAINING_ROOT, phase)
    return [mz.run_episode((mz.DEVELOPMENT_ROOT if phase == "development" else mz.TRAINING_ROOT, phase, program, e, schedule[program])) for e in range(episodes)]


def dummy_params(preferred=2):
    pi = np.full(4, 0.25)
    mu = np.zeros((4, 4))
    sig = np.full((4, 4), 0.1)
    mu[:, preferred] = 1.0
    return {"pi": pi, "mu": mu, "sig": sig}


def sim_rows(root, phase, program, episodes):
    return mz.simulate_program_controllers(root, phase, program, episodes, dummy_params(2), dummy_params(0))


def controller(rows, name):
    return [r for r in rows if r["controller"] == name]


def decision_view(rows):
    return [(r["semantic_arm"], r["semantic_policy"], r["reward"], r["explored"], r.get("component_weights")) for r in rows]


def test_regime_schedule_is_balanced_and_persistent():
    for phase, root in (("training", mz.TRAINING_ROOT), ("development", mz.DEVELOPMENT_ROOT)):
        schedule = mz.regime_schedule(root, phase)
        assert len(schedule) == mz.program_count(phase)
        assert {r: schedule.count(r) for r in mz.REGIMES} == {r: mz.program_count(phase) // 4 for r in mz.REGIMES}


def test_stream_roles_are_independent():
    a = mz.stream_seed("root", "development", 0, 0, "query_noise")
    assert a != mz.stream_seed("root", "development", 0, 1, "query_noise")
    assert a != mz.stream_seed("root", "development", 0, 0, "feedback_noise")
    assert a != mz.stream_seed("root", "validation", 0, 0, "query_noise")
    assert a != mz.stream_seed("root", "training", 0, 0, "query_noise")


def test_training_arm_order_is_exactly_balanced():
    order = mz.training_arm_order(mz.TRAINING_ROOT, 0)
    assert len(order) == mz.EPISODES_PER_PROGRAM
    assert [int(np.sum(order == a)) for a in range(4)] == [mz.EPISODES_PER_PROGRAM // 4] * 4


def test_latent_controller_prefers_frozen_semantic_arm_without_sweep():
    ctl = mz.LatentMixtureController(dummy_params(3))
    arm, q, _ = ctl.choose()
    assert arm == 3
    assert np.allclose(q, np.full(4, 0.25))
    ctl.observe(arm, -1.0)
    arm2, q2, _ = ctl.choose()
    assert arm2 == 3
    assert np.isfinite(q2).all()
    assert abs(float(np.sum(q2)) - 1.0) < 1e-12


def test_controllers_do_not_use_noiseless_errors(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes))
    altered = copy.deepcopy(episodes)
    for ep in altered:
        for policy in ep["policies"].values():
            policy["error"] += 1000.0
    changed = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, altered)
    for cname in ("within_epsilon", "latent_mixture_transfer", "placebo_mixture_transfer"):
        assert decision_view(controller(baseline, cname)) == decision_view(controller(changed, cname))


def test_controllers_do_not_use_unchosen_rewards(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline_rows = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes))
    for cname in ("within_epsilon", "latent_mixture_transfer", "placebo_mixture_transfer"):
        base = controller(baseline_rows, cname)
        altered = copy.deepcopy(episodes)
        for ep, row in zip(altered, base):
            chosen = row["semantic_policy"]
            for name, policy in ep["policies"].items():
                if name != chosen:
                    policy["reward"] += 1000.0
        changed = controller(sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, altered), cname)
        assert decision_view(base) == decision_view(changed)


def test_controllers_use_previously_chosen_reward(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline_rows = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes))
    base = controller(baseline_rows, "within_epsilon")
    altered = copy.deepcopy(episodes)
    chosen = base[0]["semantic_policy"]
    altered[0]["policies"][chosen]["reward"] -= 1000.0
    changed = controller(sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, altered), "within_epsilon")
    assert changed[0]["reward"] != base[0]["reward"]


def test_memory_resets_and_stable_semantics(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    rows = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, episodes)
    first = controller(rows, "within_epsilon")[:4]
    assert [r["semantic_arm"] for r in first] == [0, 1, 2, 3]
    assert [r["semantic_policy"] for r in first] == ["p0", "p05", "p1", "p2"]
    assert all("label" not in r for r in rows)


def test_controllers_do_not_use_regime_labels(monkeypatch):
    episodes = small_episodes(monkeypatch, 8)
    baseline = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, copy.deepcopy(episodes))
    altered = copy.deepcopy(episodes)
    for ep in altered:
        ep["regime"] = "corrupted_regime_label"
        ep["true_model"] = "corrupted_model"
        ep["noise_scale"] = 999.0
        ep["coefficient_digest"] = "corrupted_coefficients"
    changed = sim_rows(mz.DEVELOPMENT_ROOT, "development", 0, altered)
    for cname in ("within_epsilon", "latent_mixture_transfer", "placebo_mixture_transfer"):
        assert decision_view(controller(baseline, cname)) == decision_view(controller(changed, cname))


def test_transfer_fit_uses_only_chosen_rewards_not_errors(monkeypatch):
    monkeypatch.setattr(mz, "EPISODES_PER_PROGRAM", 8)
    rows = []
    for program in range(64):
        for episode in range(8):
            rows.append({"program": program, "episode": episode, "semantic_arm": episode % 4, "reward": -0.01 * program - 0.001 * (episode % 4), "error": 999.0})
    # Force exact balance despite the compact synthetic rows.
    rows = []
    for program in range(64):
        for arm in range(4):
            for rep in range(2):
                rows.append({"program": program, "episode": arm * 2 + rep, "semantic_arm": arm, "reward": -0.01 * program - 0.001 * arm, "error": 999.0})
    fit_a = mz.fit_transfer_parameters(copy.deepcopy(rows), mz.TRAINING_ROOT, False)
    altered = copy.deepcopy(rows)
    for row in altered:
        row["error"] += 1000.0
    fit_b = mz.fit_transfer_parameters(altered, mz.TRAINING_ROOT, False)
    for key in ("pi", "mu", "sig", "centroids", "assignments"):
        assert np.array_equal(fit_a[key], fit_b[key])


def test_placebo_permutation_breaks_semantic_training_mapping(monkeypatch):
    monkeypatch.setattr(mz, "EPISODES_PER_PROGRAM", 8)
    rows = []
    for program in range(64):
        for arm in range(4):
            for rep in range(2):
                rows.append({"program": program, "episode": arm * 2 + rep, "semantic_arm": arm, "reward": -0.01 * program - 0.1 * arm, "error": 0.0})
    real = mz.fit_transfer_parameters(rows, mz.TRAINING_ROOT, False)
    placebo = mz.fit_transfer_parameters(rows, mz.TRAINING_ROOT, True)
    assert not np.allclose(real["mu"], placebo["mu"])


def test_small_training_and_controller_evidence_replay_exactly(monkeypatch, tmp_path):
    monkeypatch.setattr(mz, "TRAINING_PROGRAMS", 4)
    monkeypatch.setattr(mz, "DEVELOPMENT_PROGRAMS", 4)
    monkeypatch.setattr(mz, "EPISODES_PER_PROGRAM", 8)
    monkeypatch.setattr(mz, "FIRST_QUARTER_END", 2)
    monkeypatch.setattr(mz, "FINAL_QUARTER_START", 6)
    train_out = tmp_path / "train.jsonl.gz"
    train_info = mz.generate_training_evidence(mz.TRAINING_ROOT, str(train_out), workers=2)
    assert train_info["episode_rows"] == 32
    train_rows = mz.read_evidence(str(train_out))
    assert mz.validate_training_evidence(train_rows)
    train_replay = mz.replay_evidence(mz.TRAINING_ROOT, "training", str(train_out), workers=2)
    assert train_replay["exact"]
    assert train_replay["transfer_fit_exact"]
    assert train_replay["transfer_fit_metadata_exact"]

    corrupted_train = copy.deepcopy(train_rows)
    fit_row = next(r for r in corrupted_train if r.get("row_type") == "transfer_fit" and not r.get("placebo"))
    fit_row["training_error_mean"] += 1.0
    bad_train = tmp_path / "corrupted_train.jsonl.gz"
    with gzip.open(bad_train, "wt", encoding="utf-8") as fh:
        for row in corrupted_train:
            fh.write(mz.canonical_json(row) + "\n")
    bad_train_replay = mz.replay_evidence(mz.TRAINING_ROOT, "training", str(bad_train), workers=2)
    assert not bad_train_replay["exact"]
    assert not bad_train_replay["transfer_fit_metadata_exact"]

    dev_out = tmp_path / "dev.jsonl.gz"
    dev_info = mz.generate_controller_evidence(mz.DEVELOPMENT_ROOT, "development", str(dev_out), str(train_out), workers=2)
    assert dev_info["controller_rows"] == 4 * 8 * len(mz.CONTROLLERS)
    rows = mz.read_evidence(str(dev_out))
    assert mz.validate_evidence(rows, "development")
    replay = mz.replay_evidence(mz.DEVELOPMENT_ROOT, "development", str(dev_out), workers=2)
    assert replay["episodes_exact"]
    assert replay["controllers_exact"]
    assert replay["episode_mismatches"] == 0
    assert replay["controller_mismatches"] == 0
    analysis = mz.analyze_evidence(str(dev_out), "development")
    assert set(analysis["primary"]) == {"within_epsilon_minus_transfer", "fixed_p1_minus_transfer", "placebo_minus_transfer"}
    posterior = analysis["secondary"]["posterior_diagnostics"]
    for cname in ("latent_mixture_transfer", "placebo_mixture_transfer"):
        assert set(posterior[cname]["by_regime"]) == set(mz.REGIMES)
        assert len(posterior[cname]["mean_component_weight_path"]) == 8
        for regime in mz.REGIMES:
            diag = posterior[cname]["by_regime"][regime]
            assert len(diag["mean_component_weight_path"]) == 8
            assert len(diag["final_component_weights_mean"]) == 4
            assert len(diag["final_component_weights_median"]) == 4
            assert sum(diag["final_dominant_component_counts"].values()) == 1
            assert sum(diag["semantic_action_counts"].values()) == 8

    missing_weights = copy.deepcopy(rows)
    mixture_row = next(r for r in missing_weights if r.get("record_type") == "controller_step" and r.get("controller") == "latent_mixture_transfer")
    mixture_row.pop("component_weights", None)
    with pytest.raises(mz.InvalidEvidenceError):
        mz.validate_evidence(missing_weights, "development")

    corrupted = copy.deepcopy(rows)
    controller_row = next(r for r in corrupted if r.get("record_type") == "controller_step")
    controller_row["reward"] += 1.0
    bad = tmp_path / "corrupted.jsonl.gz"
    with gzip.open(bad, "wt", encoding="utf-8") as fh:
        for row in corrupted:
            fh.write(mz.canonical_json(row) + "\n")
    bad_replay = mz.replay_evidence(mz.DEVELOPMENT_ROOT, "development", str(bad), workers=2)
    assert not bad_replay["controllers_exact"]
    assert bad_replay["decision"] == "INVALID"


