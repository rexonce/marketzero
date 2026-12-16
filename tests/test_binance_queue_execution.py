import json
import subprocess
import sys

import numpy as np
import pandas as pd

from scripts.validate_binance_queue_execution import simulate_passive_episode, simulate_queue_execution, summarize_queue_execution


def depth_frame(rows=80):
    return pd.DataFrame([
        {
            "symbol": "X",
            "time_ms": i * 1000,
            "recv_ms": i * 1000,
            "bids": [[99.0, 10.0], [98.0, 5.0]],
            "asks": [[101.0, 10.0], [102.0, 5.0]],
        }
        for i in range(rows)
    ])


def trade_frame(rows):
    return pd.DataFrame(rows, columns=["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"])


def test_end_of_queue_buy_fills_only_after_visible_queue_is_consumed():
    trades = trade_frame([
        ["X", 5000, 5000, 1, 99.0, 5.0, True],
        ["X", 6000, 6000, 2, 99.0, 6.0, True],
    ])
    episodes = simulate_queue_execution(depth_frame(), trades, episode_interval_seconds=10, timeout_seconds=60, markout_horizons_seconds=(30,))
    first_buy = episodes[(episodes.start_ms == 0) & (episodes.side == "buy")].iloc[0]
    assert first_buy["filled"] is True or bool(first_buy["filled"])
    assert first_buy["fill_delay_seconds"] == 6.0


def test_end_of_queue_times_out_when_visible_queue_is_not_consumed():
    trades = trade_frame([
        ["X", 5000, 5000, 1, 99.0, 5.0, True],
    ])
    episodes = simulate_queue_execution(depth_frame(), trades, episode_interval_seconds=10, timeout_seconds=60, markout_horizons_seconds=(30,))
    first_buy = episodes[(episodes.start_ms == 0) & (episodes.side == "buy")].iloc[0]
    assert not bool(first_buy["filled"])
    assert first_buy["outcome"] == "timeout"


def test_exact_queue_consumption_only_reaches_front_not_fill():
    trades = trade_frame([
        ["X", 5000, 5000, 1, 99.0, 10.0, True],
    ])
    episodes = simulate_queue_execution(depth_frame(), trades, episode_interval_seconds=10, timeout_seconds=60, markout_horizons_seconds=(30,))
    first_buy = episodes[(episodes.start_ms == 0) & (episodes.side == "buy")].iloc[0]
    assert not bool(first_buy["filled"])


def test_trade_through_level_implies_fill_without_cancellation():
    trades = trade_frame([
        ["X", 5000, 5000, 1, 98.5, 1.0, True],
    ])
    episodes = simulate_queue_execution(depth_frame(), trades, episode_interval_seconds=10, timeout_seconds=60, markout_horizons_seconds=(30,))
    first_buy = episodes[(episodes.start_ms == 0) & (episodes.side == "buy")].iloc[0]
    assert bool(first_buy["filled"])
    assert first_buy["fill_delay_seconds"] == 5.0


def test_delayed_pre_entry_trade_does_not_fill_order():
    depth = depth_frame()
    trade = trade_frame([["X", 1500, 500, 1, 98.5, 1.0, True]])
    episode = simulate_passive_episode(depth, trade, 1, "buy", 60.0, (30,))
    assert episode is not None
    assert not bool(episode["filled"])


def test_sell_queue_uses_aggressive_buyer_side():
    trades = trade_frame([
        ["X", 5000, 5000, 1, 101.0, 11.0, False],
    ])
    episodes = simulate_queue_execution(depth_frame(), trades, episode_interval_seconds=10, timeout_seconds=60, markout_horizons_seconds=(30,))
    first_sell = episodes[(episodes.start_ms == 0) & (episodes.side == "sell")].iloc[0]
    assert bool(first_sell["filled"])
    assert first_sell["fill_delay_seconds"] == 5.0


def test_summary_timeout_only_markouts_are_null_not_nan():
    episodes = pd.DataFrame([
        {
            "symbol": "X", "side": "buy", "filled": False, "fill_delay_seconds": np.nan,
            "queue_ahead": 1.0, "initial_spread_bps": 1.0,
            "net_markout_30s_bps": 0.5, "adverse_30s_bps": 1.0,
        }
    ])
    out = summarize_queue_execution(episodes, 30)
    row = out["symbols"][0]
    assert row["filled_mean_net_markout_bps"] is None
    assert row["timeout_mean_adverse_bps"] == 1.0
    json.dumps(out, allow_nan=False)


def test_summary_without_markout_columns_still_reports_fill_stats():
    episodes = pd.DataFrame([
        {"symbol": "X", "side": "buy", "filled": True, "fill_delay_seconds": 1.0, "queue_ahead": 2.0, "initial_spread_bps": 1.0}
    ])
    out = summarize_queue_execution(episodes, 30)
    row = out["symbols"][0]
    assert row["fill_rate"] == 1.0
    assert row["filled_mean_net_markout_bps"] is None
    json.dumps(out, allow_nan=False)


def test_summary_and_empty_cli(tmp_path):
    empty = summarize_queue_execution(pd.DataFrame())
    assert empty["episodes"] == 0
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    completed = subprocess.run(
        [sys.executable, "scripts/validate_binance_queue_execution.py", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["research_only"] is True


def test_episode_features_use_only_causal_trade_and_book_history():
    depth = depth_frame()
    trades = trade_frame([
        ["X", 5000, 5000, 1, 99.0, 5.0, True],
        ["X", 6000, 6000, 2, 101.0, 3.0, False],
    ])
    episodes = simulate_queue_execution(depth, trades, episode_interval_seconds=10, timeout_seconds=60, markout_horizons_seconds=(30,))
    first_buy = episodes[(episodes.start_ms == 0) & (episodes.side == "buy")].iloc[0]
    assert first_buy["same_side_aggression_10s"] == 0.0
    second_buy = episodes[(episodes.start_ms == 10000) & (episodes.side == "buy")].iloc[0]
    assert second_buy["same_side_aggression_10s"] == 5.0
    assert second_buy["opposite_side_aggression_10s"] == 3.0
    assert second_buy["queue_per_same_side_aggression_10s"] == 2.0
    assert second_buy["log_queue_ahead"] == float(np.log1p(10.0))


def test_probes_intersecting_depth_capture_gap_are_not_counted_as_timeouts():
    first = depth_frame(21)
    second = depth_frame(181).iloc[100:].copy()
    depth = pd.concat([first, second], ignore_index=True)
    episodes = simulate_queue_execution(depth, trade_frame([]), episode_interval_seconds=10, timeout_seconds=30, markout_horizons_seconds=(30,))
    buy_starts = sorted(episodes[episodes.side == "buy"]["start_ms"].unique())
    assert 0 not in buy_starts
    assert 10_000 not in buy_starts
    assert 100_000 in buy_starts


def test_quick_fill_before_depth_gap_is_not_discarded_by_post_fill_outage():
    first = depth_frame(21)
    second = depth_frame(181).iloc[100:].copy()
    depth = pd.concat([first, second], ignore_index=True)
    trades = trade_frame([["X", 5_000, 5_000, 1, 98.5, 1.0, True]])
    episodes = simulate_queue_execution(depth, trades, episode_interval_seconds=10, timeout_seconds=30, markout_horizons_seconds=(30,))
    first_buy = episodes[(episodes.start_ms == 0) & (episodes.side == "buy")].iloc[0]
    assert bool(first_buy["filled"])
    assert first_buy["fill_delay_seconds"] == 5.0
