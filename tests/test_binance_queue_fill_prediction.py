import numpy as np
import pandas as pd

from scripts.validate_binance_queue_fill_prediction import chronological_masks, episode_export_rows, fit_binary_probabilities, policy_rows, prepare_frame, simulate_streaming_segments


def synthetic_episodes():
    rows = []
    for i in range(100):
        rows.append({
            "symbol": "X",
            "side": "buy" if i % 2 == 0 else "sell",
            "start_ms": i * 30_000,
            "event_ms": i * 30_000 + 5_000,
            "filled": i % 3 == 0,
            "net_markout_60s_bps": 1.0 if i % 3 == 0 else np.nan,
            "initial_spread_bps": 1.0,
            "log_queue_ahead": 1.0,
        })
    return pd.DataFrame(rows)


def test_prepare_frame_adds_zero_inflated_passive_value_and_features():
    frame, columns = prepare_frame(synthetic_episodes(), 60)
    assert "passive_value_bps" in frame
    assert frame.loc[~frame["filled"], "passive_value_bps"].eq(0.0).all()
    assert "initial_spread_bps" in columns
    assert "side_buy" in columns
    assert any(c.startswith("symbol_") for c in columns)


def test_chronological_masks_purge_full_markout_horizon():
    frame, _columns = prepare_frame(synthetic_episodes(), 60)
    train, val, test = chronological_masks(frame)
    starts = frame["start_ms"].to_numpy()
    boundary1 = frame["start_ms"].iloc[int(len(frame) * 0.60)]
    boundary2 = frame["start_ms"].iloc[int(len(frame) * 0.80)]
    assert frame.loc[train, "label_end_ms"].max() < boundary1
    assert starts[val].min() >= boundary1
    assert frame.loc[val, "label_end_ms"].max() < boundary2
    assert starts[test].min() >= boundary2
    assert train.sum() and val.sum() and test.sum()


def test_prepare_frame_retains_fills_with_missing_markout_and_uses_actual_quote_delay():
    episodes = pd.DataFrame([{
        "symbol": "X", "side": "buy", "start_ms": 0, "event_ms": 5_000,
        "filled": True, "net_markout_60s_bps": np.nan, "quote_delay_60s_ms": 700,
        "initial_spread_bps": 1.0,
    }])
    frame, _columns = prepare_frame(episodes, 60)
    assert len(frame) == 1
    assert np.isnan(frame.iloc[0]["passive_value_bps"])
    assert frame.iloc[0]["label_end_ms"] == 65_700
    assert frame.iloc[0]["value_label_available"] is False or bool(frame.iloc[0]["value_label_available"]) is False


def test_single_class_binary_model_returns_constant_probabilities():
    x = np.zeros((10, 2), dtype=np.float32)
    y = np.zeros(10, dtype=np.float32)
    train = np.ones(10, dtype=bool)
    probabilities, model_type = fit_binary_probabilities(x, y, train)
    assert model_type == "constant_single_class_train"
    assert np.all(probabilities < 1.0) and np.all(probabilities >= 0.0)


def test_policy_threshold_is_fixed_from_validation_not_test_future():
    frame = pd.DataFrame({
        "filled": [True] * 20,
    })
    test = np.zeros(20, dtype=bool); test[10:] = True
    val = np.zeros(20, dtype=bool); val[:10] = True
    score = np.array([0.9] * 9 + [0.8] + [0.7] * 9 + [1.0])
    realized = np.ones(20)
    rows = policy_rows(frame, test, val, {"model": score}, realized)
    selected = [row for row in rows if row["policy"] == "top10_model"]
    assert selected and selected[0]["episodes"] == 1
    # The final test row is selected only because it exceeds the validation-frozen threshold;
    # the threshold is not recomputed from that future test score itself.
    assert np.quantile(score[val], 0.9) < 1.0


def depth_segment(start_index, stop_index):
    rows = []
    for i in range(start_index, stop_index):
        rows.append({
            "symbol": "X", "time_ms": i * 1000, "recv_ms": i * 1000,
            "bids": [[99.0, 10.0], [98.0, 5.0]], "asks": [[101.0, 10.0], [102.0, 5.0]],
        })
    return pd.DataFrame(rows)


def test_streaming_segments_carry_fills_across_hourly_rollover():
    first = depth_segment(0, 60)
    second = depth_segment(60, 121)
    empty = pd.DataFrame(columns=["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"])
    trades = pd.DataFrame([["X", 65_000, 65_000, 1, 98.5, 1.0, True]], columns=empty.columns)
    episodes = simulate_streaming_segments([(first, empty), (second, trades)], 10.0, 60.0, 30)
    row = episodes[(episodes.start_ms == 50_000) & (episodes.side == "buy")].iloc[0]
    assert bool(row["filled"])
    assert row["fill_delay_seconds"] == 15.0


def test_constant_scores_do_not_create_fake_top_decile_policy():
    frame = pd.DataFrame({"filled": [True] * 20})
    test = np.ones(20, dtype=bool)
    val = np.ones(20, dtype=bool)
    rows = policy_rows(frame, test, val, {"constant": np.full(20, 0.5)}, np.ones(20))
    assert all(row["policy"] != "top10_constant" for row in rows)


def test_streaming_segments_keep_probe_phase_across_rollover():
    first = depth_segment(3, 60)
    second = depth_segment(63, 121)
    empty = pd.DataFrame(columns=["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"])
    episodes = simulate_streaming_segments([(first, empty), (second, empty)], 10.0, 20.0, 5)
    starts = sorted(episodes[episodes.side == "buy"]["start_ms"].unique())
    diffs = [b - a for a, b in zip(starts, starts[1:])]
    assert min(diffs) >= 10_000
    assert not episodes.duplicated(["symbol", "side", "start_ms"]).any()


def test_capture_gap_does_not_create_false_timeout_or_history():
    first = depth_segment(0, 31)
    second = depth_segment(100, 251)
    empty = pd.DataFrame(columns=["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"])
    episodes = simulate_streaming_segments([(first, empty), (second, empty)], 10.0, 60.0, 30)
    buy_starts = sorted(episodes[episodes.side == "buy"]["start_ms"].unique())
    assert 20_000 not in buy_starts
    assert all(start < 100_000 or start >= 130_000 for start in buy_starts)


def test_overlapping_capture_segments_do_not_double_count_fill_volume():
    first = depth_segment(0, 71)
    second = depth_segment(60, 151)
    columns = ["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"]
    trade = pd.DataFrame([["X", 65_000, 65_000, 99, 99.0, 6.0, True]], columns=columns)
    episodes = simulate_streaming_segments([(first, trade), (second, trade)], 10.0, 60.0, 30)
    row = episodes[(episodes.start_ms == 50_000) & (episodes.side == "buy")].iloc[0]
    assert not bool(row["filled"])


def test_short_tail_before_rollover_does_not_count_as_full_warmup():
    first = depth_segment(59, 61)
    second = depth_segment(61, 181)
    empty = pd.DataFrame(columns=["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"])
    episodes = simulate_streaming_segments([(first, empty), (second, empty)], 10.0, 20.0, 5)
    buy_starts = sorted(episodes[episodes.side == "buy"]["start_ms"].unique())
    assert all(start < 61_000 or start >= 91_000 for start in buy_starts)


def test_overlapping_tail_preserves_unique_prior_file_trade():
    first = depth_segment(20, 81)
    second = depth_segment(60, 181)
    columns = ["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"]
    trade = pd.DataFrame([["X", 65_000, 65_000, 101, 99.0, 11.0, True]], columns=columns)
    empty = pd.DataFrame(columns=columns)
    episodes = simulate_streaming_segments([(first, trade), (second, empty)], 10.0, 60.0, 30)
    row = episodes[(episodes.start_ms == 60_000) & (episodes.side == "buy")].iloc[0]
    assert bool(row["filled"])
    assert row["fill_delay_seconds"] == 5.0


def test_duplicate_trade_uses_earliest_arrival_not_file_order():
    first = depth_segment(20, 81)
    second = depth_segment(60, 181)
    columns = ["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"]
    late_copy = pd.DataFrame([["X", 70_000, 65_000, 102, 99.0, 11.0, True]], columns=columns)
    early_copy = pd.DataFrame([["X", 65_000, 65_000, 102, 99.0, 11.0, True]], columns=columns)
    episodes = simulate_streaming_segments([(first, late_copy), (second, early_copy)], 10.0, 60.0, 30)
    row = episodes[(episodes.start_ms == 50_000) & (episodes.side == "buy")].iloc[0]
    assert bool(row["filled"])
    assert row["fill_delay_seconds"] == 15.0


def test_filled_execution_savings_is_spread_capture_not_post_fill_markout():
    episode = {
        "symbol": "X", "side": "buy", "start_ms": 0, "event_ms": 5_000,
        "filled": True, "net_markout_60s_bps": -7.0, "capture_bps": 1.2,
        "immediate_taker_cost_bps": 1.2, "initial_spread_bps": 2.4,
    }
    frame, _columns = prepare_frame(pd.DataFrame([episode]), 60)
    row = frame.iloc[0]
    assert row["required_execution_value_bps"] == 1.2
    assert row["execution_savings_vs_taker_bps"] == 2.4


def test_timeout_cleanup_cost_and_taker_savings_are_causal_labels():
    depth = depth_segment(0, 121).copy()
    depth.at[depth.index[depth["recv_ms"] == 60_000][0], "asks"] = [[102.0, 10.0], [103.0, 5.0]]
    empty = pd.DataFrame(columns=["symbol", "recv_ms", "transact_time", "agg_trade_id", "price", "quantity", "is_buyer_maker"])
    episode = None
    import scripts.validate_binance_queue_execution as qe
    for side in ("buy",):
        episode = qe.simulate_passive_episode(depth, empty, 0, side, 60.0, (60,), episode_start_ms=0)
    assert episode is not None and not bool(episode["filled"])
    assert episode["cleanup_cost_bps"] == 200.0
    frame, _columns = prepare_frame(pd.DataFrame([episode]), 60)
    row = frame.iloc[0]
    assert row["required_execution_value_bps"] == -200.0
    assert row["execution_savings_vs_taker_bps"] == -100.0


def test_timeout_label_end_includes_cleanup_quote_delay():
    episode = {
        "symbol": "X", "side": "buy", "start_ms": 0, "event_ms": 60_000,
        "filled": False, "net_markout_60s_bps": np.nan,
        "cleanup_cost_bps": 2.0, "cleanup_quote_delay_ms": 1_500,
        "immediate_taker_cost_bps": 1.0, "capture_bps": 1.0,
        "initial_spread_bps": 2.0,
    }
    frame, _columns = prepare_frame(pd.DataFrame([episode]), 60)
    assert frame.iloc[0]["label_end_ms"] == 62_000


def test_policy_execution_metrics_do_not_condition_on_passive_markout_availability():
    frame = pd.DataFrame({"filled": [True] * 20})
    test = np.ones(20, dtype=bool)
    val = np.ones(20, dtype=bool)
    realized = np.full(20, np.nan)
    realized[:10] = 1.0
    execution = np.linspace(0.5, 1.5, 20)
    score = np.linspace(0.0, 1.0, 20)
    rows = policy_rows(frame, test, val, {"score": score}, realized, execution)
    baseline = rows[0]
    assert baseline["episodes"] == 20
    assert baseline["value_label_coverage"] == 0.5
    assert baseline["execution_label_coverage"] == 1.0
    assert baseline["mean_execution_savings_vs_taker_bps"] == 1.0
    selected = next(row for row in rows if row["policy"] == "top10_score")
    assert selected["execution_label_coverage"] == 1.0


def test_episode_export_all_preserves_split_labels_and_purge_gaps():
    frame = pd.DataFrame({
        "symbol": ["X", "X", "X"],
        "side": ["buy", "buy", "sell"],
        "start_ms": [0, 30_000, 60_000],
        "event_ms": [5_000, 35_000, 65_000],
        "label_end_ms": [65_000, 95_000, 125_000],
        "filled": [True, False, True],
        "initial_spread_bps": [1.0, 1.0, 2.0],
    })
    train = np.array([True, False, False])
    val = np.array([False, False, False])
    test = np.array([False, False, True])
    realized = np.array([1.0, np.nan, 2.0])
    execution = np.array([0.5, -1.0, 1.5])
    scores = {"toy": np.array([0.1, 0.2, 0.3])}
    rows = episode_export_rows(frame, ["initial_spread_bps"], scores, train, val, test, "all", realized, execution)
    assert [row["split"] for row in rows] == ["train", "purged_boundary_gap", "test"]
    assert rows[1]["passive_value_bps"] is None
    test_rows = episode_export_rows(frame, ["initial_spread_bps"], scores, train, val, test, "test", realized, execution)
    assert len(test_rows) == 1 and test_rows[0]["split"] == "test"
    assert test_rows[0]["score_toy"] == 0.3


def test_missing_cleanup_quote_does_not_change_timeout_split_membership():
    base = {
        "symbol": "X", "side": "buy", "start_ms": 0, "event_ms": 60_000,
        "filled": False, "net_markout_60s_bps": np.nan,
        "cleanup_cost_bps": 2.0, "immediate_taker_cost_bps": 1.0,
        "capture_bps": 1.0, "initial_spread_bps": 2.0,
    }
    missing = dict(base)
    delayed = dict(base, cleanup_quote_delay_ms=1_500)
    frame, _columns = prepare_frame(pd.DataFrame([missing, delayed]), 60)
    assert frame["label_end_ms"].tolist() == [62_000, 62_000]
