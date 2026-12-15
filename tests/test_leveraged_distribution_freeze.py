import json

from scripts.freeze_leveraged_distribution_shadow import build_freeze_rows, first_rate_captures, latest_event_rows


def row(symbol="MUU", amount=0.5, captured="2026-12-15T19:00:00+00:00", ex_date="2026-12-29"):
    return {
        "symbol": symbol,
        "company_name": "Example leveraged ETF",
        "ex_date": ex_date,
        "dividend_rate_usd": amount,
        "captured_utc": captured,
    }


def test_first_capture_controls_discovery_and_latest_controls_amount():
    rows = [row(amount=0.4, captured="2026-12-15T19:00:00+00:00"), row(amount=0.5, captured="2026-12-15T19:15:00+00:00")]
    first = first_rate_captures(rows, {"MUU"})
    latest = latest_event_rows(rows, {"MUU"})
    frozen = build_freeze_rows(first, latest, set(), "2026-12-15T19:20:00+00:00")
    assert len(frozen) == 1
    item = frozen[0]
    assert item["discovery_captured_utc"].startswith("2026-12-15T19:00:00")
    assert item["first_captured_dividend_rate_usd"] == 0.4
    assert item["dividend_rate_usd_at_freeze"] == 0.5
    assert item["late_discovery"] is False
    assert item["entry_delays_after_effective_discovery_secs"][0] == 300


def test_existing_keys_and_missing_or_nonpositive_rates_do_not_freeze():
    rows = [row()]
    first = first_rate_captures(rows + [row(amount=0.0), row(symbol="AAPL")], {"MUU"})
    latest = latest_event_rows(rows + [row(amount=0.0), row(symbol="AAPL")], {"MUU"})
    frozen = build_freeze_rows(first, latest, {"MUU|2026-12-29"}, "2026-12-15T19:20:00+00:00")
    assert frozen == []
    assert "AAPL|2026-12-29" not in first



def test_freeze_lag_moves_effective_entries_out_of_hindsight_window():
    rows = [row(captured="2026-12-15T19:00:00+00:00")]
    first = first_rate_captures(rows, {"MUU"})
    latest = latest_event_rows(rows, {"MUU"})
    item = build_freeze_rows(first, latest, set(), "2026-12-15T21:00:00+00:00")[0]
    assert item["discovery_captured_utc"].startswith("2026-12-15T19:00:00")
    assert item["effective_discovery_utc"].startswith("2026-12-15T21:00:00")
    assert item["freeze_lag_after_calendar_capture_hours"] == 2.0
