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
