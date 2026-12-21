from scripts.replay_binance_samevenue_live_forward import (
    first_at_or_after,
    latest_at_or_before,
    synchronized_entry_quotes,
)


def test_quote_lookup_uses_sorted_rows_exactly():
    rows = [{"ms": 100}, {"ms": 200}, {"ms": 400}]
    assert first_at_or_after(rows, 200)["ms"] == 200
    assert first_at_or_after(rows, 201)["ms"] == 400
    assert first_at_or_after(rows, 401) is None
    assert latest_at_or_before(rows, 200)["ms"] == 200
    assert latest_at_or_before(rows, 399)["ms"] == 200
    assert latest_at_or_before(rows, 99) is None


def test_synchronized_entry_requires_both_quotes_fresh():
    spots = [{"ms": 1000, "bid": 99, "ask": 100}, {"ms": 2000, "bid": 98, "ask": 99}]
    perps = [{"ms": 1500, "bid": 101, "ask": 102}, {"ms": 2100, "bid": 100, "ask": 101}]
    got = synchronized_entry_quotes(spots, perps, 900, max_age_ms=2000)
    assert got is not None
    spot, perp, ts = got
    assert ts == 1500
    assert spot["ms"] == 1000
    assert perp["ms"] == 1500
