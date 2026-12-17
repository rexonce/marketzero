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
    total, rows, missing = funding_cashflows(freeze, tmp_path, 300)
    assert len(rows) == 2
    assert total > 0.0
    assert missing == []
