from scripts.issuer_amount_triggered_snapshot_race_monitor import exact_amount_rows, exdate_snapshot_ms
from scripts.freeze_bstock_snapshot_race_entry import parse_ms


def amount_row(symbol="SQQQ", ex_date="2026-12-23", amount=0.5, source="proshares_official_distribution_api", captured="2026-12-22T21:30:00Z"):
    return {
        "symbol": symbol,
        "ex_date": ex_date,
        "dividend_rate_usd": amount,
        "source": source,
        "captured_utc": captured,
    }


def test_exact_amount_rows_accepts_official_positive_amounts():
    rows = exact_amount_rows([amount_row()])
    row = rows[("SQQQ", "2026-12-23")]
    assert row["dividend_rate_usd"] == 0.5
    assert row["captured_ms"] == parse_ms("2026-12-22T21:30:00Z")


def test_exact_amount_rows_rejects_estimated_secondary_zero_and_old_rows():
    rows = [
        amount_row(source="yahoo_public_chart_dividend_event"),
        amount_row(amount=0.0),
        amount_row(ex_date="2026-09-23"),
        amount_row(source="tradr_official_capgains_pdf") | {"amount_status": "estimated"},
    ]
    assert exact_amount_rows(rows, min_ex_date="2026-12-01") == {}


def test_exact_amount_rows_keeps_latest_causal_capture():
    older = amount_row(amount=0.4, captured="2026-12-22T21:30:00Z")
    newer = amount_row(amount=0.5, captured="2026-12-22T21:35:00Z")
    rows = exact_amount_rows([newer, older])
    assert rows[("SQQQ", "2026-12-23")]["dividend_rate_usd"] == 0.5


def test_exdate_snapshot_is_twenty_et_prior_day():
    assert exdate_snapshot_ms("2026-12-23") == parse_ms("2026-12-23T01:00:00Z")
    assert exdate_snapshot_ms("2026-09-23") == parse_ms("2026-09-23T00:00:00Z")


def test_net70_amount_yield_uses_execution_price_not_midpoint():
    from scripts.issuer_amount_triggered_snapshot_race_monitor import net70_amount_yield_bp

    assert abs(net70_amount_yield_bp(0.5, 50.0) - 70.0) < 1e-9
    assert net70_amount_yield_bp(0.5, 50.5) < 70.0
    assert net70_amount_yield_bp(0.0, 50.0) is None


def test_later_zero_amount_supersedes_earlier_positive_amount():
    positive = amount_row(amount=0.5, captured="2026-12-22T21:30:00Z")
    cancelled = amount_row(amount=0.0, captured="2026-12-22T21:45:00Z")
    assert exact_amount_rows([positive, cancelled]) == {}


def test_future_correction_does_not_suppress_currently_valid_amount():
    positive = amount_row(amount=0.5, captured="2026-12-22T21:30:00Z")
    future_cancel = amount_row(amount=0.0, captured="2026-12-22T21:45:00Z")
    asof = parse_ms("2026-12-22T21:40:00Z")
    rows = exact_amount_rows([positive, future_cancel], asof_ms=asof)
    assert rows[("SQQQ", "2026-12-23")]["dividend_rate_usd"] == 0.5
    assert exact_amount_rows([positive, future_cancel], asof_ms=parse_ms("2026-12-22T21:46:00Z")) == {}


def test_event_still_current_detects_superseding_zero(tmp_path):
    import json
    from scripts.issuer_amount_triggered_snapshot_race_monitor import event_still_current

    positive = amount_row(amount=0.5, captured="2026-12-22T21:30:00Z")
    cancelled = amount_row(amount=0.0, captured="2026-12-22T21:45:00Z")
    path = tmp_path / "calendar.jsonl"
    key = ("SQQQ", "2026-12-23")
    event = exact_amount_rows([positive])[key]
    asof = parse_ms("2026-12-22T21:46:00Z")
    path.write_text(json.dumps(positive) + "\n" + json.dumps(cancelled) + "\n")
    assert event_still_current(path, key, event, None, asof) is False
    path.write_text(json.dumps(positive) + "\n")
    assert event_still_current(path, key, event, None, asof) is True


def test_decision_window_waits_until_six_hours_before_snapshot():
    from scripts.issuer_amount_triggered_snapshot_race_monitor import within_decision_window

    snapshot = parse_ms("2026-12-23T01:00:00Z")
    assert within_decision_window("2026-12-23", snapshot - 6 * 3600 * 1000 - 1000, 6 * 3600) is False
    assert within_decision_window("2026-12-23", snapshot - 6 * 3600 * 1000, 6 * 3600) is True


def test_tax_adjusted_amount_treats_capital_gain_as_gross():
    from scripts.issuer_amount_triggered_snapshot_race_monitor import tax_adjusted_amount_usd
    amount, detail = tax_adjusted_amount_usd({
        "dividend_rate_usd": 1.0,
        "distribution_components_usd": {
            "cash_dividend": 0.2,
            "short_term_capital_gain": 0.7,
            "long_term_capital_gain": 0.1,
        },
    })
    assert round(amount, 8) == 0.94
    assert detail["tax_model"].startswith("capital_gain")


def test_tax_adjusted_amount_falls_back_to_net70_without_components():
    from scripts.issuer_amount_triggered_snapshot_race_monitor import tax_adjusted_amount_usd
    amount, _detail = tax_adjusted_amount_usd({"dividend_rate_usd": 1.0})
    assert round(amount, 8) == 0.7


def test_tax_adjusted_amount_ignores_unavailable_components():
    from scripts.issuer_amount_triggered_snapshot_race_monitor import tax_adjusted_amount_usd
    amount, _detail = tax_adjusted_amount_usd({
        "dividend_rate_usd": 1.0,
        "distribution_components_usd": {"cash_dividend": "N/A", "short_term_capital_gain": "N/A"},
    })
    assert round(amount, 8) == 0.7


def test_tax_adjusted_amount_never_exceeds_gross_payout():
    from scripts.issuer_amount_triggered_snapshot_race_monitor import tax_adjusted_amount_usd
    amount, _detail = tax_adjusted_amount_usd({
        "dividend_rate_usd": 1.0,
        "distribution_components_usd": {"short_term_capital_gain": 1.4},
    })
    assert amount == 1.0
