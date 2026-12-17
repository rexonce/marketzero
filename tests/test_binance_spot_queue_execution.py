import pandas as pd

from scripts.validate_binance_spot_queue_execution import simulate_spot_passive_episode, summarize_spot_queue_execution


def quotes():
    return pd.DataFrame([
        {"symbol": "AAA", "recv_ms": 0, "bid": 99.0, "ask": 101.0, "bid_qty": 1.0, "ask_qty": 1.0, "mid": 100.0},
        {"symbol": "AAA", "recv_ms": 10_000, "bid": 97.0, "ask": 99.0, "bid_qty": 1.0, "ask_qty": 1.0, "mid": 98.0},
        {"symbol": "AAA", "recv_ms": 35_000, "bid": 97.0, "ask": 99.0, "bid_qty": 1.0, "ask_qty": 1.0, "mid": 98.0},
        {"symbol": "AAA", "recv_ms": 70_000, "bid": 97.0, "ask": 99.0, "bid_qty": 1.0, "ask_qty": 1.0, "mid": 98.0},
    ])


def test_passive_buy_fill_after_queue_is_consumed_has_adverse_markout():
    trades = pd.DataFrame([
        {"symbol": "AAA", "trade_time_ms": 5_000, "recv_ms": 5_000, "agg_id": 1, "price": 99.0, "quantity": 1.1, "buyer_maker": True},
    ])
    out = simulate_spot_passive_episode(quotes(), trades, 0, "buy", 60.0, (30,))
    assert out["filled"] is True
    assert out["fill_delay_seconds"] == 5.0
    assert out["capture_bps"] == 100.0
    assert round(out["net_markout_30s_bps"], 6) == -100.0


def test_passive_sell_ignores_seller_initiated_trades():
    trades = pd.DataFrame([
        {"symbol": "AAA", "trade_time_ms": 5_000, "recv_ms": 5_000, "agg_id": 1, "price": 101.0, "quantity": 2.0, "buyer_maker": True},
    ])
    out = simulate_spot_passive_episode(quotes(), trades, 0, "sell", 10.0, (30,))
    assert out["filled"] is False
    assert out["outcome"] == "timeout"


def test_summary_groups_symbol_and_side():
    episodes = pd.DataFrame([
        {"symbol": "AAA", "side": "buy", "filled": True, "fill_delay_seconds": 1.0, "queue_ahead": 1.0, "initial_spread_bps": 10.0, "net_markout_30s_bps": -1.0, "adverse_30s_bps": -2.0},
        {"symbol": "AAA", "side": "buy", "filled": False, "fill_delay_seconds": float("nan"), "queue_ahead": 1.0, "initial_spread_bps": 10.0, "net_markout_30s_bps": float("nan"), "adverse_30s_bps": 3.0},
    ])
    summary = summarize_spot_queue_execution(episodes, 30)
    row = summary["symbols"][0]
    assert row["fill_rate"] == 0.5
    assert row["filled_mean_net_markout_bps"] == -1.0
    assert row["timeout_mean_adverse_bps"] == 3.0


def test_exact_queue_volume_does_not_fill_after_float_rounding():
    q = quotes()
    q.loc[0, "bid_qty"] = 0.3
    trades = pd.DataFrame([
        {"symbol": "AAA", "trade_time_ms": 1_000, "recv_ms": 1_000, "agg_id": 1, "price": 99.0, "quantity": 0.1, "buyer_maker": True},
        {"symbol": "AAA", "trade_time_ms": 2_000, "recv_ms": 2_000, "agg_id": 2, "price": 99.0, "quantity": 0.2, "buyer_maker": True},
    ])
    out = simulate_spot_passive_episode(q, trades, 0, "buy", 10.0, (30,))
    assert out["filled"] is False


def test_summary_reports_every_requested_horizon():
    episodes = pd.DataFrame([
        {"symbol": "AAA", "side": "buy", "filled": True, "fill_delay_seconds": 1.0, "queue_ahead": 1.0, "initial_spread_bps": 10.0,
         "net_markout_30s_bps": -1.0, "adverse_30s_bps": -2.0, "net_markout_60s_bps": -2.0, "adverse_60s_bps": -3.0},
    ])
    summary = summarize_spot_queue_execution(episodes, 30)
    assert sorted(summary["horizons"]) == ["30", "60"]
    assert summary["horizons"]["60"][0]["filled_mean_net_markout_bps"] == -2.0


def test_loader_deduplicates_mirrored_trades_and_tracks_depth_coverage(tmp_path):
    from scripts.validate_binance_spot_queue_execution import load_spot_stream_rows
    import json
    path = tmp_path / "tape.jsonl"
    rows = [
        {"type": "spot_depth20", "symbol": "AAA", "recv_ms": 1, "bids": [[99, 1]], "asks": [[101, 1]]},
        {"type": "spot_book_ticker", "recv_ms": 1, "symbols": {"AAA": {"bid": 99, "ask": 101, "bid_qty": 1, "ask_qty": 1}, "BBB": {"bid": 9, "ask": 11, "bid_qty": 1, "ask_qty": 1}}},
        {"type": "spot_agg_trades", "symbol": "AAA", "recv_ms": 2, "trades": [{"agg_id": 7, "price": 99.0, "quantity": 1.0, "trade_time_ms": 2, "buyer_maker": True}]},
        {"type": "spot_agg_trades", "symbol": "AAA", "recv_ms": 3, "trades": [{"agg_id": 7, "price": 99.0, "quantity": 1.0, "trade_time_ms": 2, "buyer_maker": True}]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    loaded_quotes, loaded_trades, coverage = load_spot_stream_rows([path])
    assert len(loaded_trades) == 1
    assert coverage == {"AAA"}
    assert set(loaded_quotes["symbol"]) == {"AAA", "BBB"}


def test_trade_rows_count_as_coverage_when_depth_snapshot_missing(tmp_path):
    import json
    from scripts.validate_binance_spot_queue_execution import analyze_spot_queue_execution

    path = tmp_path / "tape.jsonl"
    rows = [
        {"type": "spot_book_ticker", "recv_ms": 0, "symbols": {"AAA": {"bid": 99, "ask": 101, "bid_qty": 1, "ask_qty": 1}, "BBB": {"bid": 9, "ask": 11, "bid_qty": 1, "ask_qty": 1}}},
        {"type": "spot_book_ticker", "recv_ms": 70_000, "symbols": {"AAA": {"bid": 99, "ask": 101, "bid_qty": 1, "ask_qty": 1}, "BBB": {"bid": 9, "ask": 11, "bid_qty": 1, "ask_qty": 1}}},
        {"type": "spot_agg_trades", "symbol": "BBB", "recv_ms": 2, "trades": [{"agg_id": 7, "price": 9.0, "quantity": 2.0, "trade_time_ms": 2, "buyer_maker": True}]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    out = analyze_spot_queue_execution([path], 30.0, 60.0, (30,))
    assert out["trade_coverage_symbols"] == ["BBB"]
    assert {row["symbol"] for row in out["summary"]["symbols"]} == {"BBB"}


def test_trade_only_tape_returns_zero_episodes_instead_of_crashing(tmp_path):
    import json
    from scripts.validate_binance_spot_queue_execution import analyze_spot_queue_execution

    path = tmp_path / "tape.jsonl"
    path.write_text(json.dumps({"type": "spot_agg_trades", "symbol": "BBB", "recv_ms": 2, "trades": [{"agg_id": 7, "price": 9.0, "quantity": 2.0, "trade_time_ms": 2, "buyer_maker": True}]}) + "\n")
    out = analyze_spot_queue_execution([path], 30.0, 60.0, (30,))
    assert out["episode_rows"] == 0
    assert out["summary"]["episodes"] == 0


def test_quote_only_tape_has_no_trade_coverage_and_zero_episodes(tmp_path):
    import json
    from scripts.validate_binance_spot_queue_execution import analyze_spot_queue_execution

    path = tmp_path / "tape.jsonl"
    rows = [
        {"type": "spot_book_ticker", "recv_ms": 0, "symbols": {"AAA": {"bid": 99, "ask": 101, "bid_qty": 1, "ask_qty": 1}}},
        {"type": "spot_book_ticker", "recv_ms": 70_000, "symbols": {"AAA": {"bid": 99, "ask": 101, "bid_qty": 1, "ask_qty": 1}}},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    out = analyze_spot_queue_execution([path], 30.0, 60.0, (30,))
    assert out["trade_coverage_symbols"] == []
    assert out["episode_rows"] == 0
    assert out["summary"]["episodes"] == 0
