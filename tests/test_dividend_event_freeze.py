import json

from scripts.freeze_dividend_event_shadow import build_freeze_rows, latest_calendar_events, reference_time_for_event


def event(symbol="AVGO", amount=0.72, ex_date="2026-12-21", captured="2026-12-15T18:00:00+00:00"):
    return {
        "symbol": symbol,
        "ex_date": ex_date,
        "dividend_rate_usd": amount,
        "captured_utc": captured,
        "announcement_date": "2026-12-07",
    }


def test_latest_calendar_event_uses_latest_captured_revision():
    older = event(amount=0.70, captured="2026-12-15T18:00:00+00:00")
    newer = event(amount=0.72, captured="2026-12-16T18:00:00+00:00")
    events = latest_calendar_events([older, newer])
    assert events["AVGO|2026-12-21"]["dividend_rate_usd"] == 0.72


def test_reference_time_is_binance_special_funding_process_in_december():
    assert reference_time_for_event("2026-12-21") == "2026-12-21T01:00:00+00:00"


def test_freeze_rows_are_ex_ante_grid_and_skip_existing_or_low_yield():
    events = latest_calendar_events([event(), event("MRVL", 0.01, "2027-01-08")])
    rows = build_freeze_rows(
        events,
        {"AVGO", "MRVL"},
        {"AVGO": 356.0, "MRVL": 60.0},
        set(),
        min_dividend_yield_bps=5.0,
        entries_hours=[-24.0, -2.0],
        exits_hours=[2.0, 24.0],
        notional_usd=1000.0,
        freeze_utc="2026-12-15T18:30:00+00:00",
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["symbol"] == "AVGO"
    assert row["primary_test"] == {"entry_hours": -24.0, "exit_hours": 24.0, "position": "long_bstock_short_hyperliquid"}
    assert row["dividend_yield_bps"] == 0.72 / 356.0 * 10_000.0
    assert row["research_only"] is True
    assert row["live_trading_authorized"] is False

    repeated = build_freeze_rows(
        events,
        {"AVGO"},
        {"AVGO": 356.0},
        {"AVGO|2026-12-21"},
        5.0,
        [-24.0],
        [24.0],
        1000.0,
        "2026-12-15T19:00:00+00:00",
    )
    assert repeated == []


def test_summer_reference_time_uses_daylight_saving_process_time():
    assert reference_time_for_event("2026-07-15") == "2026-07-15T00:00:00+00:00"


def test_etf_without_explicit_process_time_is_skipped():
    row = event()
    row["company_name"] = "Example ETF"
    rows = build_freeze_rows(
        latest_calendar_events([row]), {"AVGO"}, {"AVGO": 356.0}, set(), 5.0,
        [-24.0], [24.0], 1000.0, "2026-12-15T18:30:00+00:00",
    )
    assert rows == []

    row["process_time_utc"] = "2026-12-21T01:00:00+00:00"
    rows = build_freeze_rows(
        latest_calendar_events([row]), {"AVGO"}, {"AVGO": 356.0}, set(), 5.0,
        [-24.0], [24.0], 1000.0, "2026-12-15T18:30:00+00:00",
    )
    assert rows[0]["reference_time_utc"] == "2026-12-21T01:00:00+00:00"


def test_elapsed_entries_are_removed_and_elapsed_primary_skips_event():
    events = latest_calendar_events([event()])
    rows = build_freeze_rows(
        events, {"AVGO"}, {"AVGO": 356.0}, set(), 5.0,
        [-72.0, -24.0, -2.0], [24.0], 1000.0, "2026-12-20T00:00:00+00:00",
    )
    assert rows[0]["entry_hours"] == [-24.0, -2.0]

    rows = build_freeze_rows(
        events, {"AVGO"}, {"AVGO": 356.0}, set(), 5.0,
        [-72.0, -24.0, -2.0], [24.0], 1000.0, "2026-12-21T00:00:00+00:00",
    )
    assert rows == []


def test_experiment_revision_creates_distinct_immutable_key():
    rows = latest_calendar_events([event(), {**event(), "experiment_revision": "processing-clock-v2"}])
    assert sorted(rows) == ["AVGO|2026-12-21", "AVGO|2026-12-21|processing-clock-v2"]
