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
    assert out["avg_price"] > 100.1
    assert out["cost_bps"] > 0.0
    sell = estimate_book_cost(book, "sell", 100.0, 1.0)
    assert sell["cost_bps"] > 0.0
    assert sell["filled_notional"] == 100.0
