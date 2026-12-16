from scripts.validate_leveraged_distribution_audited_income import regression, validation_rows


def audit_row(bp, model="m", filed="2026-07-08"):
    return {"audited_income_distribution_yield_bp": bp, "model": model, "source_filed_date": filed}


def test_audited_income_validation_matches_events_and_confirmed_zero():
    audited = {
        ("SQQQ", "2026-12-23"): audit_row(141.0),
        ("KORU", "2026-12-29"): audit_row(21.0),
    }
    history = [
        {"event_type": "leveraged_distribution_history_event", "symbol": "SQQQ", "ex_date": "2026-09-23", "gross_distribution_yield_bp": 140.2},
        {"event_type": "leveraged_distribution_history_event", "symbol": "SQQQ", "ex_date": "2026-06-24", "gross_distribution_yield_bp": 157.0},
    ]
    rows = validation_rows(audited, history, "2026-09-01", "2026-09-30", {"KORU"})
    assert len(rows) == 2
    assert any(abs(row["abs_error_bp"] - 21.0) < 1e-9 for row in rows)
    assert any(row["zero_distribution_confirmed"] for row in rows)
    metrics = regression(rows)
    assert metrics["n"] == 2
    assert metrics["mae_bp"] < 11.0


def test_duplicate_history_and_multiple_target_dates_are_counted_once():
    audited = {
        ("SQQQ", "2026-12-23"): audit_row(141.0),
        ("SQQQ", "2027-03-24"): audit_row(141.0),
    }
    event = {"event_type": "leveraged_distribution_history_event", "symbol": "SQQQ", "ex_date": "2026-09-23", "gross_distribution_yield_bp": 140.2}
    rows = validation_rows(audited, [event, dict(event)], "2026-09-01", "2026-09-30", set())
    assert len(rows) == 1


def test_post_event_filing_is_not_causal_evidence():
    audited = {("SQQQ", "2026-12-23"): audit_row(141.0, filed="2026-09-23")}
    history = [{"event_type": "leveraged_distribution_history_event", "symbol": "SQQQ", "ex_date": "2026-09-23", "gross_distribution_yield_bp": 140.2}]
    assert validation_rows(audited, history, "2026-09-01", "2026-09-30", set()) == []


def test_unit_invalid_audited_rows_are_not_scored():
    audited = {("SQQQ", "2026-12-23"): audit_row(9050.0, model="audited_ncsrs_net_investment_income_runrate_v1")}
    history = [{"event_type": "leveraged_distribution_history_event", "symbol": "SQQQ", "ex_date": "2026-09-23", "gross_distribution_yield_bp": 140.2}]
    assert validation_rows(audited, history, "2026-09-01", "2026-09-30", set()) == []
