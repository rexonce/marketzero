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
