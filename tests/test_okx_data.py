from marketzero.okx_data import estimate_book_cost


def test_estimate_book_cost_walks_linear_swap_depth():
    book = {
        "bids": [["99.9", "100"], ["99.8", "100"]],
        "asks": [["100.1", "1"], ["100.2", "100"]],
    }
    # ctVal 1 means each contract at 100.1 is $100.1 notional; a $200 buy
    # consumes the first level and part of the second.
    out = estimate_book_cost(book, "buy", 200.0, 1.0)
    assert out["complete"]
    assert abs(out["avg_price"] - (200.0 / ((100.1 / 100.1) + (99.9 / 100.2)))) < 1e-9
    assert 14.0 < out["cost_bps"] < 16.0
    sell = estimate_book_cost(book, "sell", 100.0, 1.0)
    assert sell["cost_bps"] > 0.0
    assert sell["filled_notional"] == 100.0


def test_fetch_funding_history_since_accepts_timezone_start(monkeypatch):
    import pandas as pd
    import marketzero.okx_data as od
    page = pd.DataFrame({
        "calc_time": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "last_funding_rate": [0.0, 0.0],
    })
    monkeypatch.setattr(od, "fetch_funding_history", lambda *a, **k: page)
    out = od.fetch_funding_history_since("BTCUSDT", "2025-12-31T00:00:00Z")
    assert len(out) == 2


def test_apply_rebalance_band_preserves_small_nonzero_deviations():
    import numpy as np
    from scripts.funding_carry_paper import apply_rebalance_band
    state = np.array([0.100, -0.100, 0.100])
    target = np.array([0.105, -0.105, 0.0])
    out = apply_rebalance_band(target, state, 0.01)
    assert out[0] == state[0]
    assert out[1] == state[1]
    assert out[2] == 0.0


def test_stored_weight_quantization_matches_band_boundary():
    import numpy as np
    from scripts.funding_carry_paper import apply_rebalance_band, stored_weight_vector

    raw_target = np.array([0.0100004])
    state = np.zeros(1)
    stored = stored_weight_vector(raw_target)
    assert stored[0] == 0.01
    assert apply_rebalance_band(stored, state, 0.01)[0] == 0.0
