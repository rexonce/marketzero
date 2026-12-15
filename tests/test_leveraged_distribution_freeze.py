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



def test_binance_support_notice_parses_snapshot_and_skips_after_freeze():
    announcement = {
        "id": 1,
        "title": "Binance Will Support test",
        "published_at": "2026-12-15T10:00:00+00:00",
        "text": "Users with MUUB holdings on the record date snapshot at 2026-12-29 01:00 (UTC) will be eligible.",
    }
    from scripts.freeze_leveraged_distribution_shadow import binance_distribution_calendar_rows
    rows = binance_distribution_calendar_rows([announcement])
    assert len(rows) == 1
    assert rows[0]["symbol"] == "MUU"
    assert rows[0]["dividend_rate_usd"] is None
    first = first_rate_captures(rows, {"MUU"})
    latest = latest_event_rows(rows, {"MUU"})
    frozen = build_freeze_rows(first, latest, set(), "2026-12-15T10:15:00+00:00")
    assert len(frozen) == 1
    assert frozen[0]["reference_time_utc"] == "2026-12-29T01:00:00+00:00"
    too_late = build_freeze_rows(first, latest, set(), "2026-12-29T01:00:00+00:00")
    assert too_late == []



def test_null_binance_notice_does_not_erase_positive_amount_and_latest_snapshot_wins():
    amount_first = row(amount=0.5, captured="2026-12-15T19:00:00+00:00", ex_date="2026-12-29")
    notice_later = {
        "symbol": "MUU", "ex_date": "2026-12-29", "dividend_rate_usd": None,
        "captured_utc": "2026-12-15T19:15:00+00:00", "reference_time_utc": "2026-12-29T01:30:00+00:00",
    }
    first = first_rate_captures([amount_first, notice_later], {"MUU"})
    latest = latest_event_rows([amount_first, notice_later], {"MUU"})
    item = build_freeze_rows(first, latest, set(), "2026-12-15T19:20:00+00:00")[0]
    assert item["dividend_rate_usd_at_freeze"] == 0.5
    assert item["reference_time_utc"] == "2026-12-29T01:30:00+00:00"


def test_positive_amount_revision_supersedes_earlier_amount():
    early = row(amount=0.4, captured="2026-12-15T19:00:00+00:00")
    revised = row(amount=0.5, captured="2026-12-15T19:05:00+00:00")
    first = first_rate_captures([early, revised], {"MUU"})
    latest = latest_event_rows([early, revised], {"MUU"})
    item = build_freeze_rows(first, latest, set(), "2026-12-15T19:20:00+00:00")[0]
    assert item["first_captured_dividend_rate_usd"] == 0.4
    assert item["dividend_rate_usd_at_freeze"] == 0.5



def test_zero_amount_revision_excludes_event_instead_of_leaving_stale_positive():
    positive = row(amount=0.5, captured="2026-12-15T19:00:00+00:00")
    zero = row(amount=0.0, captured="2026-12-15T19:05:00+00:00")
    first = first_rate_captures([positive], {"MUU"})
    latest = latest_event_rows([positive, zero], {"MUU"})
    assert build_freeze_rows(first, latest, set(), "2026-12-15T19:20:00+00:00") == []


def test_amount_copied_into_later_notice_retains_source_and_capture_time():
    positive = row(amount=0.5, captured="2026-12-15T19:00:00+00:00")
    notice = {
        "symbol": "MUU", "ex_date": "2026-12-29", "dividend_rate_usd": None,
        "captured_utc": "2026-12-15T19:10:00+00:00", "reference_time_utc": "2026-12-29T01:00:00+00:00",
        "source": "binance_bstock_support_notice", "source_announcement_id": 123,
    }
    latest = latest_event_rows([positive, notice], {"MUU"})["MUU|2026-12-29"]
    assert latest["reference_time_utc"] == "2026-12-29T01:00:00+00:00"
    assert latest["dividend_rate_usd"] == 0.5
    assert latest["dividend_amount_captured_utc"] == "2026-12-15T19:00:00+00:00"
    assert latest["dividend_amount_source"] == "nasdaq_calendar"
    assert latest["dividend_amount_source_announcement_id"] is None


def test_issuer_schedule_rows_create_amount_unknown_controls():
    from scripts.freeze_leveraged_distribution_shadow import issuer_schedule_rows

    rows = issuer_schedule_rows("2026-12-15T20:00:00+00:00")
    by_symbol = {row["symbol"]: row for row in rows}
    assert by_symbol["TQQQ"]["ex_date"] == "2026-12-23"
    assert by_symbol["SQQQ"]["dividend_rate_usd"] is None
    assert by_symbol["SOXS"]["ex_date"] == "2026-12-29"
    assert by_symbol["MUU"]["amount_status"] == "unknown_until_issuer_amount_notice"


def test_exact_binance_timing_survives_generic_schedule_row():
    from scripts.freeze_leveraged_distribution_shadow import latest_event_rows

    rows = [
        {"symbol": "TQQQ", "ex_date": "2026-12-23", "captured_utc": "2026-12-15T20:00:00+00:00", "dividend_rate_usd": None, "source": "proshares_quarterly_2026q4"},
        {"symbol": "TQQQ", "ex_date": "2026-12-23", "captured_utc": "2026-12-15T19:00:00+00:00", "dividend_rate_usd": None, "reference_time_utc": "2026-12-23T01:00:00+00:00", "source": "binance_bstock_support_notice"},
    ]
    assert latest_event_rows(rows, {"TQQQ"})["TQQQ|2026-12-23"]["reference_time_utc"] == "2026-12-23T01:00:00+00:00"


def test_latest_event_rows_preserves_exact_issuer_amount_over_rounded_yahoo():
    rows = [
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473413, "source": "proshares_official_distribution_api", "captured_utc": "2026-12-22T21:01:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:02:00+00:00"},
    ]
    out = latest_event_rows(rows, {"SQQQ"})
    row = next(iter(out.values()))
    assert row["dividend_rate_usd"] == 0.473413
    assert row["dividend_amount_source"] == "proshares_official_distribution_api"


def test_latest_event_rows_is_input_order_invariant_for_rounded_duplicate():
    rows = [
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473, "source": "yahoo_public_chart_dividend_event", "captured_utc": "2026-12-22T21:02:00+00:00"},
        {"symbol": "SQQQ", "ex_date": "2026-12-23", "dividend_rate_usd": 0.473413, "source": "proshares_official_distribution_api", "captured_utc": "2026-12-22T21:01:00+00:00"},
    ]
    for ordered in (rows, list(reversed(rows))):
        row = next(iter(latest_event_rows(ordered, {"SQQQ"}).values()))
        assert row["dividend_rate_usd"] == 0.473413
