import numpy as np
import pandas as pd
import pytest

from scripts.forward_margin_risk import boundary_margin_panel, decision_context_panel, forward_margin_risk, load_forward_inputs, margin_episodes


def _decision(boundary="2026-01-01 01:00:00"):
    observed = (pd.Timestamp(boundary) + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return {
        "decision_boundary": boundary,
        "ts": observed,
        "funding_forecasts": {"NVDA": {"max_leverage": 10, "metadata_available": True}},
        "liquidity": {"NVDA": {"spot_complete": True, "perp_complete": True, "perp_sell_cost_bps": 1.0}},
        "net_margin_hardened_shadow": {
            "weights": {"NVDA": 0.125},
            "scores": {"NVDA": {"assumed_leverage": 3.0}},
        },
    }


def _write_cache(tmp_path, closes, funding_times):
    cache = tmp_path / "cache"
    (cache / "binance").mkdir(parents=True)
    (cache / "hl_candles").mkdir()
    (cache / "hl_funding").mkdir()
    opens = pd.date_range("2026-01-01 00:00:00", periods=len(closes), freq="h")
    ms = (opens.view("int64") // 1_000_000).astype(np.int64)
    pd.DataFrame({"open_time": ms, "close": closes}).to_csv(cache / "binance" / "nvda_binance_1h.csv", index=False)
    pd.DataFrame({"t": ms, "c": closes}).to_csv(cache / "hl_candles" / "xyz_nvda_1h.csv", index=False)
    pd.DataFrame({
        "time": pd.to_datetime(funding_times).strftime("%Y-%m-%d %H:%M:%S.%f"),
        "funding_rate": [0.0] * len(funding_times),
    }).to_csv(cache / "hl_funding" / "xyz_nvda_funding.csv", index=False)
    return cache


def test_forward_margin_replay_liquidates_adverse_isolated_short(tmp_path):
    cache = _write_cache(
        tmp_path,
        [100.0, 110.0, 150.0, 160.0],
        pd.date_range("2026-01-01 02:00:00.010", periods=3, freq="h"),
    )
    result = forward_margin_risk([_decision()], cache, "net_margin_hardened_shadow")
    assert result["episode_count"] == 1
    assert result["liquidated_count"] == 1
    assert result["symbols"]["NVDA"]["episodes"][0]["liquidated"] is True


def test_forward_margin_replay_censors_missing_settlement(tmp_path):
    cache = _write_cache(
        tmp_path,
        [100.0, 100.0, 100.0, 100.0],
        pd.date_range("2026-01-01 02:00:00.010", periods=1, freq="h"),
    )
    result = forward_margin_risk([_decision()], cache, "net_margin_hardened_shadow")
    assert result["episode_count"] == 1
    assert result["censored_episode_count"] == 1
    assert result["symbols"]["NVDA"]["episodes"][0]["liquidated"] is None


def test_decision_context_waits_for_observation_timestamp():
    index = pd.date_range("2026-01-01 00:00:00", periods=4, freq="h")
    ctx = decision_context_panel([_decision()], index, "NVDA", "net_margin_hardened_shadow")
    assert ctx.loc[pd.Timestamp("2026-01-01 01:00:00"), "weight"] == 0.0
    assert ctx.loc[pd.Timestamp("2026-01-01 02:00:00"), "weight"] == 0.125
    assert ctx.loc[pd.Timestamp("2026-01-01 02:00:00"), "leverage"] == 3.0


def test_forward_margin_replay_censors_candle_gap(tmp_path):
    cache = tmp_path / "cache"
    (cache / "binance").mkdir(parents=True)
    (cache / "hl_candles").mkdir()
    (cache / "hl_funding").mkdir()
    opens = pd.to_datetime(["2026-01-01 00:00:00", "2026-01-01 01:00:00", "2026-01-01 03:00:00"])
    ms = (opens.view("int64") // 1_000_000).astype(np.int64)
    closes = [100.0, 100.0, 100.0]
    pd.DataFrame({"open_time": ms, "close": closes}).to_csv(cache / "binance" / "nvda_binance_1h.csv", index=False)
    pd.DataFrame({"t": ms, "c": closes}).to_csv(cache / "hl_candles" / "xyz_nvda_1h.csv", index=False)
    pd.DataFrame({
        "time": ["2026-01-01 02:00:00.010", "2026-01-01 03:00:00.010", "2026-01-01 04:00:00.010"],
        "funding_rate": [0.0, 0.0, 0.0],
    }).to_csv(cache / "hl_funding" / "xyz_nvda_funding.csv", index=False)
    result = forward_margin_risk([_decision("2026-01-01 00:00:00")], cache, "net_margin_hardened_shadow")
    episode = result["symbols"]["NVDA"]["episodes"][0]
    assert episode["liquidated"] is None
    assert episode["missing_price_hours"] == 1
    assert episode["price_censor_time"] == pd.Timestamp("2026-01-01 03:00:00")


def test_blank_funding_rate_is_missing_not_observed_zero(tmp_path):
    cache = tmp_path / "cache"
    (cache / "binance").mkdir(parents=True)
    (cache / "hl_candles").mkdir()
    (cache / "hl_funding").mkdir()
    opens = pd.date_range("2026-01-01 00:00:00", periods=4, freq="h")
    ms = (opens.view("int64") // 1_000_000).astype(np.int64)
    closes = [100.0, 100.0, 100.0, 100.0]
    pd.DataFrame({"open_time": ms, "close": closes}).to_csv(cache / "binance" / "nvda_binance_1h.csv", index=False)
    pd.DataFrame({"t": ms, "c": closes}).to_csv(cache / "hl_candles" / "xyz_nvda_1h.csv", index=False)
    pd.DataFrame({
        "time": ["2026-01-01 02:00:00.010", "2026-01-01 03:00:00.010"],
        "funding_rate": [0.0, ""],
    }).to_csv(cache / "hl_funding" / "xyz_nvda_funding.csv", index=False)
    pair, funding = load_forward_inputs(cache, "NVDA")
    panel = boundary_margin_panel(pair, funding)
    assert panel.loc[pd.Timestamp("2026-01-01 03:00:00"), "funding_observed"] == 0


def test_reopened_episode_uses_its_own_recorded_perp_impact(tmp_path):
    cache = _write_cache(
        tmp_path,
        [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        pd.date_range("2026-01-01 02:00:00.010", periods=6, freq="h"),
    )
    first = _decision("2026-01-01 01:00:00")
    second = _decision("2026-01-01 02:00:00")
    second["net_margin_hardened_shadow"]["weights"]["NVDA"] = 0.0
    third = _decision("2026-01-01 03:00:00")
    third["liquidity"]["NVDA"]["perp_sell_cost_bps"] = 20.0
    result = forward_margin_risk([first, second, third], cache, "net_margin_hardened_shadow")
    episodes = result["symbols"]["NVDA"]["episodes"]
    assert len(episodes) == 2
    assert episodes[0]["entry_fee_per_notional"] == pytest.approx(0.00055)
    assert episodes[1]["entry_fee_per_notional"] == pytest.approx(0.00245)
    assert episodes[1]["perp_impact_bps"] == 20.0


def test_gap_does_not_close_position_until_next_observed_boundary(tmp_path):
    cache = tmp_path / "cache"
    (cache / "binance").mkdir(parents=True)
    (cache / "hl_candles").mkdir()
    (cache / "hl_funding").mkdir()
    opens = pd.to_datetime([
        "2026-01-01 00:00:00", "2026-01-01 01:00:00",
        "2026-01-01 03:00:00", "2026-01-01 04:00:00",
    ])
    ms = (opens.view("int64") // 1_000_000).astype(np.int64)
    closes = [100.0] * 4
    pd.DataFrame({"open_time": ms, "close": closes}).to_csv(cache / "binance" / "nvda_binance_1h.csv", index=False)
    pd.DataFrame({"t": ms, "c": closes}).to_csv(cache / "hl_candles" / "xyz_nvda_1h.csv", index=False)
    pd.DataFrame({
        "time": pd.date_range("2026-01-01 01:00:00.010", periods=5, freq="h").strftime("%Y-%m-%d %H:%M:%S.%f"),
        "funding_rate": [0.0] * 5,
    }).to_csv(cache / "hl_funding" / "xyz_nvda_funding.csv", index=False)
    entry = _decision("2026-01-01 00:00:00")
    exit_row = _decision("2026-01-01 02:00:00")
    exit_row["net_margin_hardened_shadow"]["weights"]["NVDA"] = 0.0
    result = forward_margin_risk([entry, exit_row], cache, "net_margin_hardened_shadow")
    episode = result["symbols"]["NVDA"]["episodes"][0]
    assert episode["episode_end_time"] == pd.Timestamp("2026-01-01 04:00:00")
    assert episode["liquidated"] is None
    assert episode["price_censor_time"] == pd.Timestamp("2026-01-01 03:00:00")


def test_decision_context_does_not_need_next_candle_open_row():
    index = pd.date_range("2026-01-01 00:00:00", periods=2, freq="h")
    ctx = decision_context_panel([_decision()], index, "NVDA", "net_margin_hardened_shadow")
    assert pd.Timestamp("2026-01-01 02:00:00") in ctx.index
    assert ctx.loc[pd.Timestamp("2026-01-01 02:00:00"), "weight"] == 0.125


def _cross_context(prices_by_symbol, end="2026-01-01 04:00:00"):
    idx = pd.date_range("2026-01-01 01:00:00", periods=5, freq="h")
    out = {}
    for symbol, prices in prices_by_symbol.items():
        out[symbol] = {
            "panel": pd.DataFrame({
                "close": prices,
                "funding_rate": 0.0,
                "funding_observed": 1,
                "price_observed": 1,
            }, index=idx),
            "episodes": [{
                "start_time": pd.Timestamp("2026-01-01 01:00:00"),
                "end_time": pd.Timestamp(end),
                "weight": 0.5,
                "leverage": 3.0,
                "max_leverage": 10.0,
                "perp_impact_bps": 0.0,
            }],
        }
    return out


def test_cross_margin_offsets_winning_and_losing_shorts():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 130.0, 130.0, 130.0, 130.0],
        "B": [100.0, 70.0, 70.0, 70.0, 70.0],
    })
    result = simulate_cross_margin_account(contexts)
    assert result["liquidated"] is False
    assert result["min_margin_ratio"] == pytest.approx(6.6667, rel=1e-3)


def test_cross_margin_liquidates_when_all_shorts_adversely_gap():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 140.0, 140.0, 140.0, 140.0],
        "B": [100.0, 140.0, 140.0, 140.0, 140.0],
    })
    result = simulate_cross_margin_account(contexts)
    assert result["liquidated"] is True
    assert result["liquidation_time"] == pd.Timestamp("2026-01-01 02:00:00")


def test_cross_margin_capital_efficient_withdrawal_is_less_safe_than_retention():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 90.0, 90.0, 90.0, 90.0],
        "B": [100.0, 90.0, 90.0, 90.0, 90.0],
    })
    efficient = simulate_cross_margin_account(contexts, collateral_policy="capital_efficient")
    retained = simulate_cross_margin_account(contexts, collateral_policy="full_retention")
    assert efficient["margin_withdrawn_per_paper_equity"] > 0.0
    assert efficient["min_margin_ratio"] < retained["min_margin_ratio"]


def test_cross_margin_missing_active_price_censors_verdict():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 100.0, 100.0, 100.0, 100.0],
        "B": [100.0, 100.0, 100.0, 100.0, 100.0],
    })
    contexts["A"]["panel"].loc[pd.Timestamp("2026-01-01 03:00:00"), "price_observed"] = 0
    result = simulate_cross_margin_account(contexts)
    assert result["liquidated"] is None
    assert result["coverage_censored"] is True
    assert result["censor_time"] == pd.Timestamp("2026-01-01 03:00:00")


def test_boundary_panel_uses_causally_monitorable_mark_snapshot():
    pair = pd.DataFrame({"close": [100.0, 110.0]}, index=pd.date_range("2026-01-01 00:00:00", periods=2, freq="h"))
    funding = pd.DataFrame({"time": ["2026-01-01 02:00:00"], "funding_rate": [0.0]})
    snapshots = pd.DataFrame({
        "oracle_price": [101.0],
        "mark_price": [105.0],
    }, index=pd.to_datetime(["2026-01-01 02:03:00"]))
    panel = boundary_margin_panel(pair, funding, snapshots)
    ts = pd.Timestamp("2026-01-01 02:00:00")
    assert panel.loc[ts, "close"] == 105.0
    assert panel.loc[ts, "execution_price"] == 110.0
    assert panel.loc[ts, "funding_price"] == 101.0
    assert panel.loc[ts, "mark_snapshot_used"] == 1
    assert panel.loc[ts, "snapshot_lag_seconds"] == 180.0


def test_isolated_margin_uses_oracle_price_for_funding_notional():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00:00", periods=2, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 100.0],
        "execution_price": [100.0, 100.0],
        "funding_price": [100.0, 200.0],
        "funding_rate": [0.0, 0.001],
        "funding_observed": 1,
        "price_observed": 1,
    }, index=idx)
    result = simulate_isolated_short_margin(panel, leverage=3.0, max_leverage=10.0, taker_fee_bps=0.0)
    assert result["funding_cash_per_notional"] == pytest.approx(0.002)


def test_cross_margin_does_not_auto_top_up_after_adverse_move():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 110.0, 110.0, 110.0, 110.0],
        "B": [100.0, 110.0, 110.0, 110.0, 110.0],
    })
    result = simulate_cross_margin_account(contexts)
    initial_entry_financing = 2 * (0.5 / 3.0 + 0.5 * 4.5 / 10_000.0)
    assert result["external_margin_deposited_per_paper_equity"] == pytest.approx(initial_entry_financing)


def test_margin_episode_marks_sample_end_open_ended_and_explicit_exit_closed():
    index = pd.date_range("2026-01-01 01:00:00", periods=3, freq="h")
    ctx = pd.DataFrame({
        "weight": [0.125, 0.125, 0.0],
        "leverage": 3.0,
        "max_leverage": 10.0,
        "perp_impact_bps": 0.0,
    }, index=index)
    episodes = margin_episodes(ctx, index)
    assert episodes[0]["open_ended"] is False
    ctx.loc[:, "weight"] = 0.125
    episodes = margin_episodes(ctx, index)
    assert episodes[0]["open_ended"] is True


def test_cross_margin_censors_open_ended_symbol_when_coverage_stops():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 100.0, 100.0, 100.0, 100.0],
        "B": [100.0, 100.0, 100.0, 100.0, 100.0],
    })
    contexts["A"]["panel"] = contexts["A"]["panel"].iloc[:3].copy()
    for data in contexts.values():
        data["episodes"][0]["open_ended"] = True
    result = simulate_cross_margin_account(contexts)
    assert result["liquidated"] is None
    assert result["coverage_censored"] is True
    assert result["censor_time"] == pd.Timestamp("2026-01-01 04:00:00")


def test_cross_exit_executes_before_same_close_liquidation_check():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 140.0, 140.0, 140.0, 140.0],
        "B": [100.0, 140.0, 140.0, 140.0, 140.0],
    })
    for data in contexts.values():
        data["episodes"][0]["end_time"] = pd.Timestamp("2026-01-01 02:00:00")
        data["episodes"][0]["open_ended"] = False
    result = simulate_cross_margin_account(contexts)
    assert result["liquidated"] is False


def test_isolated_explicit_exit_skips_final_close_liquidation_check():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00:00", periods=2, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 140.0],
        "funding_rate": 0.0,
        "funding_observed": 1,
        "price_observed": 1,
    }, index=idx)
    liquidated = simulate_isolated_short_margin(panel, leverage=3.0, max_leverage=10.0)
    exited = simulate_isolated_short_margin(panel, leverage=3.0, max_leverage=10.0, liquidation_exempt_time=idx[-1])
    assert liquidated["liquidated"] is True
    assert exited["liquidated"] is False


def test_cross_margin_does_not_require_entry_hour_funding_for_new_short():
    from scripts.forward_margin_risk import simulate_cross_margin_account

    contexts = _cross_context({
        "A": [100.0, 100.0, 100.0, 100.0, 100.0],
        "B": [100.0, 100.0, 100.0, 100.0, 100.0],
    })
    contexts["B"]["episodes"][0]["start_time"] = pd.Timestamp("2026-01-01 02:00:00")
    contexts["B"]["panel"].loc[pd.Timestamp("2026-01-01 02:00:00"), "funding_observed"] = 0
    result = simulate_cross_margin_account(contexts)
    assert result["liquidated"] is False
    assert result["coverage_censored"] is False


def test_isolated_exit_exemption_does_not_skip_censored_early_liquidation():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 140.0, 140.0, 140.0],
        "funding_rate": 0.0,
        "funding_observed": 1,
        "price_observed": [1, 1, 0, 1],
    }, index=idx)
    result = simulate_isolated_short_margin(
        panel, leverage=3.0, max_leverage=10.0, taker_fee_bps=0.0,
        liquidation_exempt_time=pd.Timestamp("2026-01-01 04:00:00"),
    )
    assert result["liquidated"] is True
    assert result["liquidation_time"] == pd.Timestamp("2026-01-01 02:00:00")


def test_isolated_exit_boundary_does_not_distort_min_margin_ratio():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00:00", periods=2, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 140.0],
        "funding_rate": 0.0,
        "funding_observed": 1,
        "price_observed": 1,
    }, index=idx)
    result = simulate_isolated_short_margin(
        panel, leverage=3.0, max_leverage=10.0, taker_fee_bps=0.0,
        liquidation_exempt_time=idx[-1],
    )
    assert result["liquidated"] is False
    assert result["min_margin_ratio"] > 1.0


def test_isolated_min_ratio_survives_liquidation_before_sample_end():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 140.0, 90.0, 90.0],
        "funding_rate": 0.0,
        "funding_observed": 1,
        "price_observed": 1,
    }, index=idx)
    result = simulate_isolated_short_margin(panel, leverage=3.0, max_leverage=10.0, taker_fee_bps=0.0)
    assert result["liquidated"] is True
    assert result["min_margin_ratio"] <= 1.0
