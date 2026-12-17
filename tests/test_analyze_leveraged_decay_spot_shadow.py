from scripts.analyze_leveraged_decay_spot_shadow import sweep_quantity


def test_sweep_quantity_walks_multiple_levels():
    row = sweep_quantity([[10.0, 1.0], [11.0, 2.0]], 2.0)
    assert row["complete"] is True
    assert row["vwap"] == 10.5
    assert row["notional_usd"] == 21.0

from scripts.analyze_leveraged_decay_spot_shadow import exact_funding_events


def test_exact_funding_events_use_next_funding_timestamp_not_fixed_grid():
    rows = [
        {"ms": 50, "symbol": "X", "next_funding_ms": 100, "price": 10.0, "rate": 0.001},
        {"ms": 90, "symbol": "X", "next_funding_ms": 100, "price": 11.0, "rate": 0.002},
        {"ms": 110, "symbol": "X", "next_funding_ms": 200, "price": 12.0, "rate": 0.003},
    ]
    events = exact_funding_events(rows, {"X"}, 0, 150)["X"]
    assert len(events) == 1
    assert events[0]["boundary_ms"] == 100
    assert events[0]["price"] == 11.0
    assert events[0]["rate"] == 0.002

from scripts.analyze_leveraged_decay_spot_shadow import funding_cashflows


def test_staggered_funding_events_are_not_dropped(monkeypatch, tmp_path):
    freeze = {"frozen_utc": "1970-01-01T00:00:00+00:00", "openings": [{"status": "frozen", "leveraged_symbol": "X", "leveraged_short_quantity": -1.0}, {"status": "frozen", "leveraged_symbol": "Y", "leveraged_short_quantity": -2.0}]}
    scan = [
        {"ms": 50, "symbol": "X", "next_funding_ms": 100, "price": 10.0, "rate": 0.001},
        {"ms": 150, "symbol": "Y", "next_funding_ms": 200, "price": 20.0, "rate": 0.002},
    ]
    monkeypatch.setattr("scripts.analyze_leveraged_decay_spot_shadow.funding_event_scan_rows", lambda *args: scan)
    monkeypatch.setattr("scripts.analyze_leveraged_decay_spot_shadow.funding_coverage_gaps", lambda *args: [])
    total, rows, missing = funding_cashflows(freeze, tmp_path, 300)
    assert len(rows) == 2
    assert total > 0.0
    assert missing == []

from scripts.analyze_leveraged_decay_spot_shadow import funding_coverage_gaps


def test_funding_coverage_accepts_pending_first_settlement_with_continuous_marks():
    rows = [{"ms": ms, "symbol": "X", "next_funding_ms": 1_000_000, "price": 1.0, "rate": 0.0} for ms in range(0, 200_001, 60_000)]
    assert funding_coverage_gaps(rows, {"X"}, 0, 200_000) == []


def test_funding_coverage_flags_interior_gap_even_with_prior_rows():
    rows = [
        {"ms": 0, "symbol": "X", "next_funding_ms": 1_000_000, "price": 1.0, "rate": 0.0},
        {"ms": 600_000, "symbol": "X", "next_funding_ms": 1_000_000, "price": 1.0, "rate": 0.0},
    ]
    assert funding_coverage_gaps(rows, {"X"}, 0, 600_000)

from scripts.analyze_leveraged_decay_spot_shadow import append_funding_event_archive, funding_event_archive_path, load_funding_event_archive


def test_funding_archive_keeps_newest_pre_settlement_observation(tmp_path):
    path = tmp_path / "archive.jsonl"
    events = {"X": [{"boundary_ms": 100, "ms": 90, "price": 10.0, "rate": 0.001}]}
    append_funding_event_archive(path, events, 110)
    events = {"X": [{"boundary_ms": 100, "ms": 99, "price": 11.0, "rate": 0.001}]}
    append_funding_event_archive(path, events, 120)
    rows = load_funding_event_archive(path, {"X"}, 0, 130)["X"]
    assert len(rows) == 1
    assert rows[0]["ms"] == 99
    assert rows[0]["price"] == 11.0


def test_funding_archive_hides_events_detected_after_replay_target(tmp_path):
    path = tmp_path / "archive.jsonl"
    events = {"X": [{"boundary_ms": 100, "ms": 90, "price": 10.0, "rate": 0.001}]}
    append_funding_event_archive(path, events, 130)
    assert load_funding_event_archive(path, {"X"}, 0, 120)["X"] == []
    assert len(load_funding_event_archive(path, {"X"}, 0, 130)["X"]) == 1


def test_custom_mark_tapes_get_separate_funding_archives(tmp_path):
    production = funding_event_archive_path(tmp_path, "spot_archive")
    other = funding_event_archive_path(tmp_path / "copy", "spot_archive")
    assert production != other
    assert "spot_archive" in production.name


def test_funding_archive_accepts_earlier_rediscovery_of_same_mark(tmp_path):
    path = tmp_path / "archive.jsonl"
    event = {"X": [{"boundary_ms": 100, "ms": 90, "price": 10.0, "rate": 0.001}]}
    append_funding_event_archive(path, event, 130)
    append_funding_event_archive(path, event, 110)
    assert len(load_funding_event_archive(path, {"X"}, 0, 120)["X"]) == 1
