from scripts.validate_leveraged_distribution_audited_income import regression, validation_rows


def test_audited_income_validation_matches_events_and_confirmed_zero():
    audited = {
        ("SQQQ", "2026-12-23"): {"audited_income_distribution_yield_bp": 141.0, "model": "m"},
        ("KORU", "2026-12-29"): {"audited_income_distribution_yield_bp": 21.0, "model": "m"},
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
