from statistical_rules import (
    calibration_decision,
    classify_direction,
    classify_practical_magnitude,
    geometric_structural_status,
    pair_abs12_structural_status,
    paired_summary,
)


def test_direction_classification_exact_labels():
    assert classify_direction(0.01, 0.2) == "POSITIVE"
    assert classify_direction(-0.2, -0.01) == "NEGATIVE"
    assert classify_direction(-0.1, 0.1) == "INCONCLUSIVE"


def test_magnitude_classification_exact_labels():
    assert classify_practical_magnitude(0.251, 0.4) == "POSITIVE-PRACTICAL"
    assert classify_practical_magnitude(-0.4, -0.251) == "NEGATIVE-PRACTICAL"
    assert classify_practical_magnitude(-0.25, 0.25) == "EVIDENCE-OF-NEGLIGIBLE"
    assert classify_practical_magnitude(0.01, 0.4) == "NOT-ESTABLISHED"


def test_calibration_exact_boundaries_are_uncertain():
    c_star = 1.5559808476
    lower = c_star - 0.10
    upper = c_star + 0.10
    eps = 1e-12
    assert calibration_decision(c_hat=c_star, ci_low=lower + eps, ci_high=upper - eps)["status"] == "CALIBRATION-PASS"
    assert calibration_decision(c_hat=c_star, ci_low=lower, ci_high=upper - eps)["status"] == "CALIBRATION-UNCERTAIN"
    assert calibration_decision(c_hat=c_star, ci_low=lower + eps, ci_high=upper)["status"] == "CALIBRATION-UNCERTAIN"
    assert calibration_decision(c_hat=c_star, ci_low=lower - eps, ci_high=upper - eps)["status"] == "CALIBRATION-UNCERTAIN"
    assert calibration_decision(c_hat=c_star, ci_low=lower + eps, ci_high=upper + eps)["status"] == "CALIBRATION-UNCERTAIN"
    assert calibration_decision(c_hat=c_star, ci_low=lower - eps, ci_high=lower)["status"] == "CALIBRATION-UNCERTAIN"
    assert calibration_decision(c_hat=c_star, ci_low=upper, ci_high=upper + eps)["status"] == "CALIBRATION-UNCERTAIN"
    assert calibration_decision(c_hat=c_star, ci_low=lower - eps, ci_high=lower - eps)["status"] == "CALIBRATION-FAIL"
    assert calibration_decision(c_hat=c_star, ci_low=upper + eps, ci_high=upper + 2 * eps)["status"] == "CALIBRATION-FAIL"


def test_paired_summary_uses_frozen_normal_form():
    s = paired_summary([0.0, 1.0, 2.0, 3.0])
    assert s.n == 4
    assert s.mean == 1.5
    assert abs((s.ci_high - s.mean) - 1.96 * s.se) < 1e-12


def test_structural_labels():
    assert pair_abs12_structural_status(0.01) == "LOCAL-INFERENCE-SUFFICIENT"
    assert pair_abs12_structural_status(-0.01) == "UNKNOWN"
    assert geometric_structural_status(True) == "STRUCTURAL-SHORTCUT"
    assert geometric_structural_status(False) == "UNKNOWN"
