from scripts.freeze_leveraged_distribution_decisions import latest_forecast_row
from scripts.freeze_leveraged_distribution_ensemble_forecast import ensemble_rows, latest_rows
from scripts.validate_leveraged_distribution_structural import regression_metrics


def test_equal_weight_ensemble_combines_latest_rows():
    trailing = {("SQQQ", "2026-12-23"): {"forecast_distribution_yield_bp": 100.0, "event_key": "t", "confidence": "low"}}
    structural = {("SQQQ", "2026-12-23"): {"structural_distribution_yield_bp": 150.0, "event_key": "s"}}
    rows = ensemble_rows(trailing, structural, 1_800_000_000_000)
    assert len(rows) == 1
    assert rows[0]["ensemble_distribution_yield_bp"] == 125.0
    assert rows[0]["net_70pct_ensemble_yield_bp"] == 87.5
    assert rows[0]["ensemble_mode"] == "equal_weight_structural_trailing"


def test_ensemble_falls_back_without_structural_row():
    trailing = {("UVXY", "2026-12-23"): {"forecast_distribution_yield_bp": 0.0, "confidence": "no_evidence"}}
    rows = ensemble_rows(trailing, {}, 1_800_000_000_000)
    assert rows[0]["ensemble_mode"] == "trailing_only_no_evidence"
    assert rows[0]["confidence"] == "no_evidence"


def test_structural_row_is_not_diluted_by_no_evidence_trailing_zero():
    trailing = {("INTW", "2026-12-29"): {"forecast_distribution_yield_bp": 0.0, "confidence": "no_evidence"}}
    structural = {("INTW", "2026-12-29"): {"structural_distribution_yield_bp": 50.0, "event_key": "s"}}
    rows = ensemble_rows(trailing, structural, 1_800_000_000_000)
    assert rows[0]["ensemble_distribution_yield_bp"] == 50.0
    assert rows[0]["ensemble_mode"] == "structural_only_trailing_no_evidence"
    assert rows[0]["confidence"] == "very_low"


def test_regression_metrics_reports_error_and_correlation():
    rows = [
        {"pred": 10.0, "actual_yield_bp": 12.0},
        {"pred": 20.0, "actual_yield_bp": 18.0},
        {"pred": 30.0, "actual_yield_bp": 30.0},
    ]
    out = regression_metrics(rows, "pred")
    assert out["n"] == 3
    assert out["mae_bp"] == 4.0 / 3.0
    assert out["pearson"] > 0.98


def test_decision_forecast_loader_prefers_causal_ensemble_row():
    rows = [
        {"freeze_type": "leveraged_distribution_amount_forecast", "symbol": "SQQQ", "ex_date": "2026-12-23", "freeze_utc": "2026-12-16T00:00:00+00:00", "model": "trailing"},
        {"freeze_type": "leveraged_distribution_ensemble_forecast", "symbol": "SQQQ", "ex_date": "2026-12-23", "freeze_utc": "2026-12-16T00:00:00+00:00", "model": "ensemble"},
        {"freeze_type": "leveraged_distribution_ensemble_forecast", "symbol": "SQQQ", "ex_date": "2026-12-23", "freeze_utc": "2026-12-17T00:00:00+00:00", "model": "future"},
    ]
    row = latest_forecast_row(rows, "SQQQ", "2026-12-23", 1_797_400_000_000)
    assert row["model"] == "ensemble"


def test_latest_rows_respects_backdated_freeze_time(tmp_path):
    import json

    path = tmp_path / "rows.jsonl"
    rows = [
        {"freeze_type": "leveraged_distribution_structural_forecast", "symbol": "SQQQ", "ex_date": "2026-12-23", "freeze_utc": "2026-12-16T01:00:00+00:00", "structural_distribution_yield_bp": 10.0},
        {"freeze_type": "leveraged_distribution_structural_forecast", "symbol": "SQQQ", "ex_date": "2026-12-23", "freeze_utc": "2026-12-16T03:00:00+00:00", "structural_distribution_yield_bp": 99.0},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    cutoff = 1_797_386_800_000  # 2026-12-16T02:06:40Z
    out = latest_rows(path, "leveraged_distribution_structural_forecast", cutoff)
    assert out[("SQQQ", "2026-12-23")]["structural_distribution_yield_bp"] == 10.0


def test_audited_negative_control_overrides_structural_only_forecast():
    structural = {("MVLL", "2026-12-29"): {"structural_distribution_yield_bp": 250.0, "event_key": "s"}}
    overrides = {("MVLL", "2026-12-29"): {"ensemble_distribution_yield_override_bp": 0.0, "override_reason": "audited net investment and realized losses"}}
    rows = ensemble_rows({}, structural, 1_800_000_000_000, overrides)
    assert rows[0]["ensemble_distribution_yield_bp"] == 0.0
    assert rows[0]["confidence"] == "negative_control"
    assert rows[0]["audited_tax_override"]["override_reason"].startswith("audited")


def test_audited_override_missing_yield_fails_closed():
    structural = {("MVLL", "2026-12-29"): {"structural_distribution_yield_bp": 250.0}}
    overrides = {("MVLL", "2026-12-29"): {"override_reason": "incomplete evidence"}}
    try:
        ensemble_rows({}, structural, 1_800_000_000_000, overrides)
    except ValueError as exc:
        assert "missing ensemble_distribution_yield_override_bp" in str(exc)
    else:
        raise AssertionError("missing override yield must fail closed")



def test_weighted_ensemble_can_prioritize_realized_trailing_evidence():
    trailing = {("MUU", "2026-12-29"): {"forecast_distribution_yield_bp": 40.0, "event_key": "t", "confidence": "low"}}
    structural = {("MUU", "2026-12-29"): {"structural_distribution_yield_bp": 120.0, "event_key": "s"}}
    rows = ensemble_rows(trailing, structural, 1_800_000_000_000, trailing_weight=0.75)
    assert rows[0]["ensemble_distribution_yield_bp"] == 60.0
    assert rows[0]["ensemble_mode"] == "weighted_0.75_trailing_structural"
    assert rows[0]["model"] == "nport_trailing_weighted_v2"



def test_degenerate_weight_cannot_disguise_single_source_as_blend():
    trailing = {("MUU", "2026-12-29"): {"forecast_distribution_yield_bp": 40.0, "confidence": "low"}}
    structural = {("MUU", "2026-12-29"): {"structural_distribution_yield_bp": 120.0}}
    for weight in (0.0, 1.0):
        try:
            ensemble_rows(trailing, structural, 1_800_000_000_000, trailing_weight=weight)
        except ValueError as exc:
            assert "strictly between 0 and 1" in str(exc)
        else:
            raise AssertionError("degenerate weights must fail closed")


def test_audited_income_blend_replaces_crude_structural_component():
    trailing = {("SOXS", "2026-12-29"): {"forecast_distribution_yield_bp": 115.0, "event_key": "t", "confidence": "low"}}
    structural = {("SOXS", "2026-12-29"): {"structural_distribution_yield_bp": 90.0, "event_key": "s"}}
    audited = {("SOXS", "2026-12-29"): {"audited_income_distribution_yield_bp": 90.5, "model": "audited_ncsrs_net_investment_income_runrate_v1_corrected_bp_units"}}
    rows = ensemble_rows(trailing, structural, 1_800_000_000_000, audited_income=audited)
    assert rows[0]["ensemble_distribution_yield_bp"] == 102.75
    assert rows[0]["ensemble_mode"] == "audited_income_0.50_trailing_0.50_v3"
    assert rows[0]["model"] == "audited_income_trailing_weighted_v3"
    assert rows[0]["structural_distribution_yield_bp"] == 90.0
    assert rows[0]["audited_income_distribution_yield_bp"] == 90.5


def test_unit_invalid_audited_income_row_fails_closed():
    trailing = {("SOXS", "2026-12-29"): {"forecast_distribution_yield_bp": 115.0, "confidence": "low"}}
    audited = {("SOXS", "2026-12-29"): {"audited_income_distribution_yield_bp": 9050.0, "model": "audited_ncsrs_net_investment_income_runrate_v1"}}
    try:
        ensemble_rows(trailing, {}, 1_800_000_000_000, audited_income=audited)
    except ValueError as exc:
        assert "unit-invalid" in str(exc)
    else:
        raise AssertionError("unit-invalid audited income rows must fail closed")


def test_backdated_freeze_excludes_filings_not_yet_public(tmp_path):
    import json
    from datetime import datetime, timezone

    path = tmp_path / "audited.jsonl"
    row = {
        "freeze_type": "leveraged_distribution_audited_income_forecast",
        "symbol": "SQQQ",
        "ex_date": "2026-12-23",
        "freeze_utc": "2026-12-10T00:00:00+00:00",
        "source_filed_date": "2026-12-16",
        "audited_income_distribution_yield_bp": 100.0,
    }
    path.write_text(json.dumps(row) + "\n")
    cutoff = int(datetime(2026, 12, 15, tzinfo=timezone.utc).timestamp() * 1000)
    assert latest_rows(path, "leveraged_distribution_audited_income_forecast", cutoff) == {}


def test_missing_requested_audited_input_fails_closed(tmp_path, monkeypatch):
    import sys

    from scripts import freeze_leveraged_distribution_ensemble_forecast as mod

    trailing = tmp_path / "trailing.jsonl"
    structural = tmp_path / "structural.jsonl"
    trailing.write_text("")
    structural.write_text("")
    monkeypatch.setattr(sys, "argv", [
        "freeze",
        "--trailing-path", str(trailing),
        "--structural-path", str(structural),
        "--audited-income-path", str(tmp_path / "missing.jsonl"),
        "--out", str(tmp_path / "out.jsonl"),
    ])
    try:
        mod.main()
    except FileNotFoundError as exc:
        assert "audited income path" in str(exc)
    else:
        raise AssertionError("missing audited input must fail closed")
