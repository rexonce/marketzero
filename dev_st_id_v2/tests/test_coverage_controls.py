import io
import json

import runner
from harness import EpisodeResult


def small_at_row():
    return {
        "row_id": "AT_TEST",
        "family": "AT",
        "timing": "target",
        "audit_channel": "informative_vs_placebo",
        "policies": ["audit1_then_commit", "fixed_S1", "pair_abs12_structure_aware"],
        "independent_blocks": 2,
        "cell_weights": 0.25,
    }


def test_expected_performance_keys_include_all_cells_arms_and_policies():
    keys = runner.expected_performance_episode_keys(small_at_row())
    assert len(keys) == 32
    assert (0, 1, "informative", "audit1_then_commit") in keys
    assert (0, 1, "placebo", "audit1_then_commit") in keys
    assert (0, 1, "informative", "fixed_S1") in keys
    assert (0, 1, "placebo", "fixed_S1") not in keys


def test_coverage_rejects_missing_cell_and_unexpected_key():
    expected = {(0, 1, "informative", "audit1_then_commit"), (0, 2, "informative", "audit1_then_commit")}
    missing = {(0, 1, "informative", "audit1_then_commit")}
    assert not runner.key_coverage_status(missing, expected)["pass"]
    unexpected = expected | {(0, 99, "informative", "audit1_then_commit")}
    status = runner.key_coverage_status(unexpected, expected)
    assert not status["pass"]
    assert status["unexpected_count"] == 1


def test_duplicate_key_is_not_equivalent_to_complete_coverage():
    expected = {(0, 1), (0, 2)}
    duplicated_prefix = {(0, 1)}
    status = runner.key_coverage_status(duplicated_prefix, expected)
    assert not status["pass"]
    assert status["missing_count"] == 1


def test_empty_performance_evidence_fails_completeness(monkeypatch):
    row = small_at_row()
    monkeypatch.setattr(runner, "generate_performance_row", lambda r: iter(()))
    result = runner.PerformanceRawProcessor(row, {"episodes": None, "history": None, "placebo": None, "invariance_writer": None}).process()
    assert not result["completeness_pass"]


def test_empty_nsym_evidence_is_not_pass(monkeypatch):
    row = {
        "row_id": "NSYM_CONTROL",
        "family": "NSYM",
        "timing": "target",
        "audit_channel": "pure_noise",
        "policies": ["audit1_then_commit", "fixed_S1", "pair_abs12_structure_aware"],
        "pairs_per_base_state": 1,
    }
    monkeypatch.setattr(runner, "iter_nsym_control", lambda r: iter(()))
    result = runner.process_nsym(row, {"episodes": None, "history": None, "invariance_writer": None})
    assert not result["pass"]
    assert not result["completeness_pass"]


def test_empty_geometric_evidence_is_not_structural_success(monkeypatch):
    row = {"row_id": "GEOMETRIC_NOISELESS", "family": "T", "timing": "not_applicable", "audit_channel": "not_used", "policies": ["geometric3_diagnostic", "oracle_best"]}
    monkeypatch.setattr(runner, "iter_noiseless_geometric_episodes", lambda r: iter(()))
    result = runner.process_geometric_raw(row, {"episodes": None, "history": None})
    assert not result["pass"]
    assert not result["completeness_pass"]
    assert result["structural_status"] == "UNKNOWN"


def dummy_episode():
    return EpisodeResult(
        row_id="AT_TEST", block_id=0, cell_id=1, arm="informative", policy="audit1_then_commit",
        actions=(), feedback=(), audits=(), visible_history=(), utility=0.0,
        noise_provenance={}, hidden_cell_id="V",
    )


def test_duplicate_performance_episode_is_detected(monkeypatch):
    row = small_at_row()
    monkeypatch.setattr(runner, "generate_performance_row", lambda r: iter([dummy_episode(), dummy_episode()]))
    handles = {"episodes": io.StringIO(), "history": io.StringIO(), "placebo": io.StringIO(), "invariance_writer": None}
    result = runner.PerformanceRawProcessor(row, handles).process()
    assert result["duplicate_episode_keys"] == 1
    assert not result["completeness_pass"]


def _write_analysis_fixture(row, path, keys):
    lines = []
    for block, cid, arm, policy in keys:
        utility = {"audit1_then_commit": 2.0, "fixed_S1": 1.0, "pair_abs12_structure_aware": 1.5}[policy]
        if arm == "placebo":
            utility -= 0.5
        lines.append(json.dumps({"row_id": row["row_id"], "block_id": block, "cell_id": cid, "arm": arm, "policy": policy, "utility": utility}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_analysis_interleaved_and_ordered_complete_inputs_are_equivalent(tmp_path):
    row = small_at_row()
    row["independent_blocks"] = 2
    all_keys = runner.expected_performance_episode_keys(row)
    ordered_keys = sorted(all_keys, key=lambda x: (x[0], x[1], x[2], x[3]))
    interleaved_keys = sorted(all_keys, key=lambda x: (x[3], x[2], x[1], x[0]))

    ordered_path = tmp_path / "ordered.jsonl"
    interleaved_path = tmp_path / "interleaved.jsonl"
    _write_analysis_fixture(row, ordered_path, ordered_keys)
    _write_analysis_fixture(row, interleaved_path, interleaved_keys)

    ordered_paired = io.StringIO()
    interleaved_paired = io.StringIO()
    ordered = runner.analyze_performance_row(row, ordered_path, ordered_paired)
    interleaved = runner.analyze_performance_row(row, interleaved_path, interleaved_paired)

    contrast = "diagnostic_informative_minus_placebo"
    assert ordered["contrasts"][contrast]["n_blocks"] == 2
    assert interleaved["contrasts"][contrast]["n_blocks"] == 2
    assert ordered["contrasts"][contrast]["mean"] == interleaved["contrasts"][contrast]["mean"] == 0.5
    assert ordered_paired.getvalue() == interleaved_paired.getvalue()
