import json
import shutil
from pathlib import Path

import pytest

import runner
from statistical_rules import calibration_decision

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "prereg" / "dev_st_id_v2_preregistration.json"
LOCK = ROOT / "requirements.lock"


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


def test_output_gate_source_order_is_integrity_then_analysis():
    source = Path(runner.__file__).read_text(encoding="utf-8")
    assert source.index("integrity_label != \"PASS\"") < source.index("analyze_performance_rows")
    assert source.index("write_json(output_dir / \"analysis\" / \"calibration.json\"") < source.index("write_contrast_summary")


def test_calibration_failure_is_not_a_confirmatory_label():
    result = calibration_decision(c_hat=2.0, ci_low=1.9, ci_high=2.1)
    assert result["status"] == "CALIBRATION-FAIL"


def test_failure_priority_prefers_protocol_over_harness():
    causes = ["INCONCLUSIVE-HARNESS", "PROTOCOL-INVALID"]
    assert runner.failure_priority(causes) == "PROTOCOL-INVALID"


def test_failure_priority_prefers_leakage_over_all():
    causes = ["PROTOCOL-INVALID", "LEAKAGE-INVALID", "INCONCLUSIVE-HARNESS"]
    assert runner.failure_priority(causes) == "LEAKAGE-INVALID"
