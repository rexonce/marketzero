from scripts.analyze_bstock_snapshot_race import analyze_snapshot_race, sell_vwap, trade_window_stats


def depth(ms, bid, ask, bid_qty=100.0, ask_qty=100.0):
    return {"type": "spot_depth20", "recv_ms": ms, "ts": str(ms), "bids": [[bid, bid_qty]], "asks": [[ask, ask_qty]]}


def test_sell_vwap_walks_visible_bid_levels():
    out = sell_vwap([[100.0, 5.0], [99.0, 5.0]], 750.0)
    assert out["complete"] is True
    assert round(out["vwap"], 4) == 99.6644
    assert out["levels_used"] == 2
    assert out["filled_notional_usd"] == 750.0


def test_snapshot_race_detects_stale_positive_bid():
    snapshot = 1_000_000
    rows = []
    for offset in (-20_000, -10_000, -4_000):
        rows.append(depth(snapshot + offset, 99.9, 100.1))
    rows.append(depth(snapshot + 1_000, 102.0, 102.5, bid_qty=5.0))
    rows.append(depth(snapshot + 5_000, 100.5, 101.0, bid_qty=20.0))
    for offset in (190_000, 240_000, 290_000):
        rows.append(depth(snapshot + offset, 97.9, 98.1))
    out = analyze_snapshot_race(rows, "MUU", snapshot, notional_usd=1000.0)
    assert out["status"] == "analyzed"
    assert out["snapshot_adjustment_bp"] < 0.0
    one = next(row for row in out["offset_metrics"] if row["offset_secs"] == 1)
    assert one["best_bid_premium_vs_equilibrium_bp"] > 300.0
    assert one["fixed_notional_sale"]["complete"] is False


def test_post_offset_never_uses_pre_snapshot_depth():
    snapshot = 1_000_000
    rows = [depth(snapshot - 5_000, 99.8, 100.0), depth(snapshot - 500, 99.9, 100.1)]
    for offset in (190_000, 240_000, 290_000):
        rows.append(depth(snapshot + offset, 97.9, 98.1))
    out = analyze_snapshot_race(rows, "MUU", snapshot)
    one = next(row for row in out["offset_metrics"] if row["offset_secs"] == 1)
    assert one["status"] == "missing_depth"


def test_trade_window_stats_deduplicates_overlapping_tapes():
    trade = {"agg_id": 7, "trade_time_ms": 1_000, "price": 10.0, "quantity": 2.0}
    rows = [
        {"type": "spot_agg_trades", "trades": [trade]},
        {"type": "spot_agg_trades", "trades": [dict(trade)]},
    ]
    out = trade_window_stats(rows, 0, 2_000)
    assert out["trade_count"] == 1
    assert out["quantity"] == 2.0
    assert out["notional_usd"] == 20.0


def test_snapshot_race_insufficient_data_fails_closed():
    out = analyze_snapshot_race([], "MUU", 1_000_000)
    assert out["status"] == "insufficient_pre_or_equilibrium_depth"


def test_websocket_book_ticker_can_supply_race_depth():
    snapshot = 1_000_000

    def ws_book(ms, bid, ask):
        return {"type": "spot_ws_book_ticker", "recv_ms": ms, "ts": str(ms), "data": {"b": str(bid), "B": "10", "a": str(ask), "A": "10"}}

    rows = [ws_book(snapshot - 5_000, 99.9, 100.1), ws_book(snapshot + 1_000, 102.0, 102.5)]
    rows.extend(ws_book(snapshot + offset, 97.9, 98.1) for offset in (190_000, 240_000, 290_000))
    out = analyze_snapshot_race(rows, "MUU", snapshot)
    assert out["status"] == "analyzed"
    one = next(row for row in out["offset_metrics"] if row["offset_secs"] == 1)
    assert one["best_bid"] == 102.0


def test_websocket_trade_window_stats_uses_raw_aggtrade_fields():
    rows = [{"type": "spot_ws_agg_trade", "data": {"a": 9, "T": 1_000, "p": "10", "q": "2", "m": True}}]
    out = trade_window_stats(rows, 0, 2_000)
    assert out["trade_count"] == 1
    assert out["quantity"] == 2.0


def test_full_depth_preferred_over_closer_top_of_book_quote():
    snapshot = 1_000_000

    def ws_book(ms, bid, ask):
        return {"type": "spot_ws_book_ticker", "recv_ms": ms, "ts": str(ms), "data": {"b": str(bid), "B": "0.1", "a": str(ask), "A": "10"}}

    def ws_depth(ms, bids, asks):
        return {"type": "spot_ws_partial_depth", "recv_ms": ms, "ts": str(ms), "data": {"bids": bids, "asks": asks}}

    rows = [ws_depth(snapshot - 5_000, [[99.9, 10]], [[100.1, 10]])]
    rows.append(ws_book(snapshot + 990, 102.0, 102.5))
    rows.append(ws_depth(snapshot + 1_100, [[102.0, 5.0], [101.0, 5.0]], [[102.5, 1.0]]))
    rows.extend(ws_depth(snapshot + offset, [[97.9, 10]], [[98.1, 10]]) for offset in (190_000, 240_000, 290_000))
    out = analyze_snapshot_race(rows, "MUU", snapshot, notional_usd=1000.0)
    one = next(row for row in out["offset_metrics"] if row["offset_secs"] == 1)
    assert one["depth_type"] == "spot_ws_partial_depth"
    assert one["fixed_notional_sale"]["levels_used"] == 2
