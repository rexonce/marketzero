import ast
import json
import shutil
from pathlib import Path

import pytest

import runner
from statistical_rules import calibration_decision

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "prereg" / "dev_st_id_v2_preregistration.json"
LOCK = ROOT / "requirements.lock"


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


def test_finalization_failure_never_returns_completed_or_writes_success_status(tmp_path, monkeypatch):
    def broken_finalize(output_dir, final_status):
        raise OSError("injected manifest publication failure")

    monkeypatch.setattr(runner, "finalize_run", broken_finalize)
    output = tmp_path / "run"
    result = runner.run_all(FROZEN, output, LOCK)
    assert result["status"] != "COMPLETED"
    assert result["artifact_validity"]["analysis_outputs_valid"] is False
    assert result["artifact_validity"]["reason"] == "finalization_error"
    assert "finalization_error" in result
    persisted = json.loads((output / "logs" / "run_status.json").read_text(encoding="utf-8"))
    assert persisted["status"] == result["status"]
    assert persisted["artifact_validity"]["analysis_outputs_valid"] is False
    classification = json.loads((output / "analysis" / "classification.json").read_text(encoding="utf-8"))
    assert classification["artifact_validity"]["analysis_outputs_valid"] is False
    assert classification["artifact_validity"]["reason"] == "finalization_error"
