import ast
import io
import json
import shutil
from pathlib import Path

import pytest

import artifacts
import runner
from statistical_rules import C_STAR, calibration_decision

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "prereg" / "dev_st_id_v2_preregistration.json"
LOCK = ROOT / "requirements.lock"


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


@pytest.fixture(autouse=True)
def block_accidental_generation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("negative runner tests must never enter data generation")

    monkeypatch.setattr(runner, "generate_raw_evidence", forbidden)


def test_existing_output_path_is_never_overwritten(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("do not overwrite", encoding="utf-8")
    before = sentinel.read_bytes()
    with pytest.raises(FileExistsError):
        runner.run_all(FROZEN, output, LOCK)
    assert sentinel.read_bytes() == before
    assert sorted(p.name for p in output.iterdir()) == ["sentinel.txt"]


def test_unapproved_preregistration_stops_before_output_creation(tmp_path):
    tampered_dir = tmp_path / "protocol"
    shutil.copytree(FROZEN.parent, tampered_dir)
    tampered = tampered_dir / "dev_st_id_v2_preregistration.json"
    data = json.loads(tampered.read_text(encoding="utf-8"))
    data["document_status"] = "TAMPERED_FOR_NEGATIVE_TEST"
    tampered.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="approved freeze"):
        runner.run_all(tampered, output, LOCK)
    assert not output.exists()


def _run_all_call_lines():
    tree = ast.parse(Path(runner.__file__).read_text(encoding="utf-8"))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_all")
    calls = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            name = None
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name:
                calls.append((node.lineno, name))
    return sorted(calls)


def test_output_gate_ast_order_is_integrity_then_analysis_then_calibration_then_labels():
    calls = _run_all_call_lines()
    positions = {}
    for wanted in ("generate_raw_evidence", "run_integrity_controls", "analyze_performance_rows", "write_json", "write_contrast_summary"):
        positions[wanted] = [line for line, name in calls if name == wanted]
    assert positions["generate_raw_evidence"][0] < positions["run_integrity_controls"][0]
    assert positions["run_integrity_controls"][0] < positions["analyze_performance_rows"][0]
    calibration_write = min(x for x in positions["write_json"] if x > positions["analyze_performance_rows"][0])
    assert calibration_write < positions["write_contrast_summary"][0]


def test_calibration_failure_is_not_a_confirmatory_label():
    result = calibration_decision(c_hat=2.0, ci_low=1.9, ci_high=2.1)
    assert result["status"] == "CALIBRATION-FAIL"


def test_failure_priority_prefers_protocol_over_harness():
    causes = ["INCONCLUSIVE-HARNESS", "PROTOCOL-INVALID"]
    assert runner.failure_priority(causes) == "PROTOCOL-INVALID"


def test_failure_priority_prefers_leakage_over_all():
    causes = ["PROTOCOL-INVALID", "LEAKAGE-INVALID", "INCONCLUSIVE-HARNESS"]
    assert runner.failure_priority(causes) == "LEAKAGE-INVALID"


def test_integrity_failure_stops_before_evaluation_and_reaches_common_finalization(tmp_path, monkeypatch):
    def fake_generation(protocol, output_dir, failure_registry=None):
        return {}

    def failing_integrity(output_dir, failure_registry=None):
        runner.record_failure(failure_registry, "INCONCLUSIVE-HARNESS", "fixture", {"type": "injected_control_failure"})
        return {"all_pass": False, "records": [{"control_id": "schema_positive_control", "fixture_id": "fixture", "pass": False, "violation_causes": [], "details": {}, "details_digest": "x"}]}

    def forbidden_analysis(*args, **kwargs):
        raise AssertionError("evaluation analysis ran despite integrity STOP")

    monkeypatch.setattr(runner, "generate_raw_evidence", fake_generation)
    monkeypatch.setattr(runner, "run_integrity_controls", failing_integrity)
    monkeypatch.setattr(runner, "analyze_performance_rows", forbidden_analysis)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert result["status"] == "INCONCLUSIVE-HARNESS"
    assert (output / "logs" / "run_status.json").exists()
    assert (output / "analysis" / "classification.json").exists()
    assert not (output / "analysis" / "contrast_summary.json").exists()


def test_simultaneous_failures_use_leakage_protocol_harness_priority():
    assert runner.failure_priority(["INCONCLUSIVE-HARNESS", "PROTOCOL-INVALID", "LEAKAGE-INVALID"]) == "LEAKAGE-INVALID"


def test_output_subdir_creation_failure_reaches_common_finalization(tmp_path, monkeypatch):
    def broken_subdirs(output_dir):
        raise OSError("injected output subdirectory failure")

    monkeypatch.setattr(runner, "create_output_subdirs", broken_subdirs)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert result["status"] == "INCONCLUSIVE-HARNESS"
    assert (output / "logs" / "run_status.json").exists()
    assert (output / "manifest" / "sha256_manifest.json").exists()
    assert result["artifact_validity"]["analysis_outputs_valid"] is False


def _patch_controlled_success_path(monkeypatch):
    def fake_generation(protocol, output_dir, failure_registry=None):
        return {}

    def passing_integrity(output_dir, failure_registry=None):
        return {"all_pass": True, "records": []}

    def fake_analysis(protocol, output_dir):
        return {
            "AT_TARGET_AUDIT1": {
                "role": "confirmatory-test-fixture",
                "references": {},
                "contrasts": {
                    "primary_informative_minus_placebo": {
                        "mean": C_STAR,
                        "ci_low": C_STAR - 0.01,
                        "ci_high": C_STAR + 0.01,
                        "n_blocks": 2,
                        "direction": "INCONCLUSIVE",
                        "magnitude": "NOT-ESTABLISHED",
                    }
                },
            }
        }

    monkeypatch.setattr(runner, "generate_raw_evidence", fake_generation)
    monkeypatch.setattr(runner, "run_integrity_controls", passing_integrity)
    monkeypatch.setattr(runner, "analyze_performance_rows", fake_analysis)


def test_manifest_failure_after_success_is_invalidated_everywhere(tmp_path, monkeypatch):
    _patch_controlled_success_path(monkeypatch)
    observed = {"saw_completed_status": False}

    def broken_manifest(run_dir, manifest_path):
        persisted = json.loads((Path(run_dir) / "logs" / "run_status.json").read_text(encoding="utf-8"))
        observed["saw_completed_status"] = persisted["status"] == "COMPLETED"
        raise OSError("injected manifest publication failure")

    monkeypatch.setattr(artifacts, "write_hash_manifest", broken_manifest)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert observed["saw_completed_status"]
    assert result["status"] == "INCONCLUSIVE-HARNESS"
    assert result["artifact_validity"]["analysis_outputs_valid"] is False
    assert result["artifact_validity"]["reason"] == "finalization_error"
    persisted = json.loads((output / "logs" / "run_status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "INCONCLUSIVE-HARNESS"
    assert persisted["artifact_validity"]["analysis_outputs_valid"] is False
    run_log = (output / "logs" / "run.log").read_text(encoding="utf-8")
    assert "exit_status=INCONCLUSIVE-HARNESS" in run_log
    assert "exit_status=COMPLETED" not in run_log
    classification = json.loads((output / "analysis" / "classification.json").read_text(encoding="utf-8"))
    assert classification["artifact_validity"]["analysis_outputs_valid"] is False
    assert classification["direction"] is None
    assert classification["magnitude"] is None
    assert classification["structural_status"] is None


def test_invalid_classification_fallback_can_never_complete(tmp_path, monkeypatch):
    _patch_controlled_success_path(monkeypatch)
    monkeypatch.setattr(runner, "classification_file_valid", lambda path, **kwargs: False)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert result["status"] == "INCONCLUSIVE-HARNESS"
    assert result["artifact_validity"]["analysis_outputs_valid"] is False
    persisted = json.loads((output / "logs" / "run_status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "INCONCLUSIVE-HARNESS"
    classification = json.loads((output / "analysis" / "classification.json").read_text(encoding="utf-8"))
    assert classification["artifact_validity"]["reason"] == "missing_or_invalid_classification_fallback"
    assert classification["direction"] is None
    assert (output / "manifest" / "sha256_manifest.json").exists()


def test_terminal_status_prioritizes_harness_over_calibration():
    assert runner.terminal_status(["CALIBRATION-FAIL", "INCONCLUSIVE-HARNESS"], "CALIBRATION-FAIL") == "INCONCLUSIVE-HARNESS"
    assert runner.terminal_status(["CALIBRATION-UNCERTAIN"], "CALIBRATION-UNCERTAIN") == "CALIBRATION-UNCERTAIN"


def test_reserve_failure_other_than_file_exists_never_writes_output(tmp_path, monkeypatch):
    def broken_reserve(output_dir):
        raise PermissionError("injected reserve permission failure")

    monkeypatch.setattr(runner, "reserve_exclusive_output_dir", broken_reserve)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert result["status"] == "INCONCLUSIVE-HARNESS"
    assert result["artifact_validity"]["reason"] == "output_not_reserved"
    assert not output.exists()


def test_classification_validator_rejects_complete_but_contradictory_success(tmp_path):
    contradictory = {
        "integrity": "INCONCLUSIVE-HARNESS",
        "identifiability": None,
        "timing": None,
        "structural_status": None,
        "direction": None,
        "magnitude": None,
        "failure_causes": ["INCONCLUSIVE-HARNESS"],
        "failure_evidence": [],
        "artifact_validity": {"analysis_outputs_valid": False},
    }
    path = tmp_path / "classification.json"
    runner.write_json(path, contradictory)
    assert not runner.classification_file_valid(
        path,
        expected_status="COMPLETED",
        failure_causes=[],
        failure_registry=[],
    )


def test_classification_validator_accepts_exact_expected_payload(tmp_path):
    expected = {
        "integrity": "PASS",
        "identifiability": {"example": True},
        "timing": {"target": "EARLY"},
        "structural_status": {"example": "UNKNOWN"},
        "direction": "INCONCLUSIVE",
        "magnitude": "NOT-ESTABLISHED",
        "failure_causes": [],
        "failure_evidence": [],
        "artifact_validity": {"analysis_outputs_valid": True, "reason": "fixture"},
    }
    path = tmp_path / "classification.json"
    runner.write_json(path, expected)
    assert runner.classification_file_valid(
        path,
        expected_payload=expected,
        expected_status="COMPLETED",
        failure_causes=[],
        failure_registry=[],
    )


def test_calibration_cause_survives_calibration_json_write_failure(tmp_path, monkeypatch):
    _patch_controlled_success_path(monkeypatch)

    def failing_calibration_analysis(protocol, output_dir):
        return {
            "AT_TARGET_AUDIT1": {
                "role": "confirmatory-test-fixture",
                "references": {},
                "contrasts": {
                    "primary_informative_minus_placebo": {
                        "mean": 3.0,
                        "ci_low": 2.9,
                        "ci_high": 3.1,
                        "n_blocks": 2,
                        "direction": "POSITIVE",
                        "magnitude": "POSITIVE-PRACTICAL",
                    }
                },
            }
        }

    original_write_json = runner.write_json

    def fail_calibration_write(path, obj):
        if Path(path).name == "calibration.json":
            raise OSError("injected calibration write failure")
        return original_write_json(path, obj)

    monkeypatch.setattr(runner, "analyze_performance_rows", failing_calibration_analysis)
    monkeypatch.setattr(runner, "write_json", fail_calibration_write)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert "CALIBRATION-FAIL" in result["failure_causes"]
    assert "INCONCLUSIVE-HARNESS" in result["failure_causes"]
    assert result["status"] == "INCONCLUSIVE-HARNESS"


def test_placebo_provenance_cause_is_registered_before_io_failure(monkeypatch):
    row = small_at_row()
    item = {
        "type": "placebo_provenance_check",
        "block_id": 0,
        "cell_id": 1,
        "pass": False,
        "details": {"type": "fixture"},
    }
    monkeypatch.setattr(runner, "generate_performance_row", lambda r: iter([item]))

    class BrokenPlaceboWriter:
        def write(self, text):
            raise OSError("injected provenance persistence failure")

    registry = []
    handles = {
        "episodes": io.StringIO(),
        "history": io.StringIO(),
        "placebo": BrokenPlaceboWriter(),
        "invariance_writer": None,
    }
    with pytest.raises(OSError, match="provenance persistence"):
        runner.PerformanceRawProcessor(row, handles, registry).process()
    assert any(
        failure["label"] == "PROTOCOL-INVALID" and failure["evidence"]["type"] == "placebo_provenance_failure"
        for failure in registry
    )


def test_classification_validator_rejects_payload_inconsistent_with_terminal_state(tmp_path):
    successful_payload = {
        "integrity": "PASS",
        "identifiability": {"example": True},
        "timing": {"target": "EARLY"},
        "structural_status": {"example": "UNKNOWN"},
        "direction": "INCONCLUSIVE",
        "magnitude": "NOT-ESTABLISHED",
        "failure_causes": [],
        "failure_evidence": [],
        "artifact_validity": {"analysis_outputs_valid": True, "reason": "fixture"},
    }
    path = tmp_path / "classification.json"
    runner.write_json(path, successful_payload)
    assert not runner.classification_file_valid(
        path,
        expected_payload=successful_payload,
        expected_status="INCONCLUSIVE-HARNESS",
        failure_causes=["INCONCLUSIVE-HARNESS"],
        failure_registry=[{"label": "INCONCLUSIVE-HARNESS", "location": "fixture", "evidence": {}}],
    )


def test_classification_payload_comparison_is_type_sensitive(tmp_path):
    expected = {
        "integrity": "PASS",
        "identifiability": {"timing_fields": {"first_legal_information_time": 1}},
        "timing": {"target": "EARLY"},
        "structural_status": {"example": "UNKNOWN"},
        "direction": "INCONCLUSIVE",
        "magnitude": "NOT-ESTABLISHED",
        "failure_causes": [],
        "failure_evidence": [],
        "artifact_validity": {"analysis_outputs_valid": True, "reason": "fixture"},
    }
    mutated = json.loads(json.dumps(expected))
    mutated["identifiability"]["timing_fields"]["first_legal_information_time"] = True
    path = tmp_path / "classification.json"
    runner.write_json(path, mutated)
    assert json.loads(path.read_text(encoding="utf-8")) == expected
    assert not runner.classification_file_valid(
        path,
        expected_payload=expected,
        expected_status="COMPLETED",
        failure_causes=[],
        failure_registry=[],
    )


@pytest.mark.parametrize("field,bad_value", [("direction", []), ("direction", {}), ("magnitude", []), ("magnitude", {})])
def test_classification_validator_rejects_unhashable_label_types_without_exception(tmp_path, field, bad_value):
    expected = {
        "integrity": "PASS",
        "identifiability": {"example": True},
        "timing": {"target": "EARLY"},
        "structural_status": {"example": "UNKNOWN"},
        "direction": "INCONCLUSIVE",
        "magnitude": "NOT-ESTABLISHED",
        "failure_causes": [],
        "failure_evidence": [],
        "artifact_validity": {"analysis_outputs_valid": True, "reason": "fixture"},
    }
    malformed = json.loads(json.dumps(expected))
    malformed[field] = bad_value
    path = tmp_path / "classification.json"
    runner.write_json(path, malformed)
    assert runner.classification_file_valid(
        path,
        expected_payload=expected,
        expected_status="COMPLETED",
        failure_causes=[],
        failure_registry=[],
    ) is False
