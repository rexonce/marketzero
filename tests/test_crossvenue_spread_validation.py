import pandas as pd
import pytest

from scripts.validate_binance_hl_crossvenue_spread import (
    causal_training_spread_annual,
    evaluate_window,
    simulate_spread_pair,
)


def panel(index, hl_rate=0.0, binance_rate=0.0):
    return pd.DataFrame({
        "binance_close": 100.0,
        "hl_close": 100.0,
        "binance_event_rate": binance_rate,
        "hl_event_rate": hl_rate,
    }, index=index)


def test_training_spread_excludes_settlement_at_entry_boundary():
    idx = pd.date_range("2026-01-01 00:00", periods=10, freq="h")
    df = panel(idx)
    df.loc[pd.Timestamp("2026-01-01 08:00"), "binance_event_rate"] = 0.0008
    before = causal_training_spread_annual(df, pd.Timestamp("2026-01-01 08:00"))
    after = causal_training_spread_annual(df, pd.Timestamp("2026-01-01 09:00"))
    assert before == pytest.approx(0.0)
    assert after == pytest.approx(-0.0008 / 9 * 24 * 365)


def test_crossvenue_spread_replay_uses_full_settlement_and_roundtrip_cost():
    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    df = panel(idx)
    df.loc[idx[1], "hl_event_rate"] = 0.001
    long_binance = simulate_spread_pair(
        df, binance_sign=1.0, hl_sign=-1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.0,
    )
    reverse = simulate_spread_pair(
        df, binance_sign=-1.0, hl_sign=1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.0,
    )
    assert long_binance["price_pnl"] == pytest.approx(0.0)
    assert long_binance["funding_pnl"] == pytest.approx(0.001)
    assert long_binance["cost_pnl"] == pytest.approx(-0.0017)
    assert long_binance["total_return"] == pytest.approx(-0.0007)
    assert long_binance["max_drawdown"] == pytest.approx(0.00085)
    assert reverse["funding_pnl"] == pytest.approx(-0.001)


def test_crossvenue_exit_cost_uses_exit_notional_and_financing_uses_elapsed_hours():
    idx = pd.to_datetime(["2026-01-01 01:00", "2026-01-01 02:00", "2026-01-01 05:00"])
    df = panel(idx)
    df["binance_close"] = [100.0, 100.0, 200.0]
    df["hl_close"] = [100.0, 100.0, 200.0]
    result = simulate_spread_pair(
        df, binance_sign=1.0, hl_sign=-1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.0,
    )
    assert result["cost_pnl"] == pytest.approx(-(0.00085 + 0.0017))
    financed = simulate_spread_pair(
        df, binance_sign=1.0, hl_sign=-1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.365,
        leverage=5.0,
    )
    assert financed["financing_pnl"] == pytest.approx(-0.365 * 0.4 * 4.0 / (24.0 * 365.0))


def test_crossvenue_window_uses_common_train_boundary_for_late_listings():
    early_idx = pd.date_range("2026-01-01", periods=24 * 20, freq="h")
    late_idx = pd.date_range("2026-01-15", periods=24 * 6, freq="h")
    result = evaluate_window({"EARLY": panel(early_idx), "LATE": panel(late_idx)}, train_days=7)
    assert [row["base"] for row in result["pairs"]] == ["EARLY"]


def test_entry_boundary_settlement_is_not_booked_to_new_position():
    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    df = panel(idx)
    df.loc[idx[0], "hl_event_rate"] = 0.001
    result = simulate_spread_pair(
        df, binance_sign=1.0, hl_sign=-1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.0,
    )
    assert result["funding_pnl"] == pytest.approx(0.0)


def test_post_entry_funding_gap_censors_replay_without_removing_causal_rank():
    idx = pd.date_range("2026-01-01", periods=24 * 12, freq="h")
    high = panel(idx)
    high["hl_event_rate"] = 0.00001
    high["hl_funding_observed"] = 1
    high.iloc[:24 * 8, high.columns.get_loc("hl_event_rate")] = 0.00001
    high.iloc[24 * 8:, high.columns.get_loc("hl_event_rate")] = 0.0
    high.iloc[-1, high.columns.get_loc("hl_funding_observed")] = 0
    low = panel(idx)
    result = evaluate_window({"HIGH": high, "LOW": low}, train_days=7)
    assert result["pairs"][0]["base"] == "HIGH"
    assert result["pairs"][0]["censored"] is True
    assert result["pairs"][0]["active_bars"] == 24 * 5 - 1


def test_ineligible_short_archive_does_not_set_common_end():
    early_idx = pd.date_range("2026-01-01", periods=24 * 20, freq="h")
    dead_idx = pd.date_range("2026-01-01", periods=24, freq="h")
    result = evaluate_window({"EARLY": panel(early_idx), "DEAD": panel(dead_idx)}, train_days=7)
    assert [row["base"] for row in result["pairs"]] == ["EARLY"]
    assert result["portfolios"]["top1_absolute_train_spread"]["bars"] == 24 * 13


def test_future_corporate_action_forces_exit_but_does_not_change_rank():
    idx = pd.date_range("2026-01-01", periods=24 * 12, freq="h")
    high = panel(idx)
    high["hl_event_rate"] = 0.00001
    low = panel(idx)
    actions = {"HIGH": [{"adjustment_boundary": idx[-24].isoformat()}]}
    result = evaluate_window({"HIGH": high, "LOW": low}, train_days=7, corporate_actions=actions)
    assert result["pairs"][0]["base"] == "HIGH"
    assert result["pairs"][0]["forced_corporate_action_exit"] == idx[-24].isoformat()
    assert result["pairs"][0]["active_bars"] == 24 * 4
