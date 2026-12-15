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


def test_entry_hour_missing_funding_does_not_censor_unearned_settlement():
    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    df = panel(idx)
    df["hl_funding_observed"] = [0, 1, 1]
    result = simulate_spread_pair(df, binance_sign=1.0, hl_sign=-1.0)
    assert result
    assert result["active_bars"] == 3
    assert result["censored"] is False


def test_first_post_entry_missing_settlement_returns_cost_padded_cash_replay():
    idx = pd.date_range("2026-01-01 01:00", periods=4, freq="h")
    df = panel(idx)
    df["hl_funding_observed"] = [1, 0, 1, 1]
    result = simulate_spread_pair(df, binance_sign=1.0, hl_sign=-1.0, financing_annual_rate=0.0)
    assert result["active_bars"] == 1
    assert result["censored"] is True
    assert len(result["step"]) == len(idx)
    assert result["total_return"] == pytest.approx(-0.0017)


def test_forced_exit_uses_latest_observed_price_not_stale_mark():
    idx = pd.date_range("2026-01-01 01:00", periods=4, freq="h")
    df = panel(idx)
    df["binance_observed"] = 1
    df["hl_observed"] = [1, 0, 1, 1]
    result = simulate_spread_pair(
        df, binance_sign=1.0, hl_sign=-1.0, forced_exit_before=idx[2], financing_annual_rate=0.0,
    )
    assert result["exit_time"] == idx[0]
    assert result["active_bars"] == 1


def test_loader_forward_fills_across_opening_hour_gap(tmp_path):
    from scripts.validate_binance_hl_crossvenue_spread import load_crossvenue_pair

    root = tmp_path
    for directory in ["binance_equity_futures", "hyperliquid_candles", "binance_equity_funding_reconstructed", "hyperliquid_funding"]:
        (root / directory).mkdir()
    opens = pd.date_range("2026-01-01", periods=111, freq="h")
    # Binance is missing the candle whose close timestamp is 02:00, while
    # Hyperliquid starts there; the 01:00 Binance close should carry forward.
    bmask = [i != 1 for i in range(len(opens))]
    bdf = pd.DataFrame({
        "open_time": (opens[bmask].astype(int) // 10**6).astype(int),
        "close": 100.0,
    })
    bdf.to_csv(root / "binance_equity_futures" / "nvdausdt_1h.csv", index=False)
    hdf = pd.DataFrame({
        "t": (opens[1:].astype(int) // 10**6).astype(int),
        "c": 200.0,
    })
    hdf.to_csv(root / "hyperliquid_candles" / "xyz_nvda_1h.csv", index=False)
    pd.DataFrame({"calc_time": [], "last_funding_rate": []}).to_csv(
        root / "binance_equity_funding_reconstructed" / "nvdausdt_funding_reconstructed.csv", index=False
    )
    pd.DataFrame({"time": [], "funding_rate": []}).to_csv(root / "hyperliquid_funding" / "xyz_nvda_funding.csv", index=False)
    loaded = load_crossvenue_pair(root, "NVDA", "xyz:NVDA")
    assert loaded.index[0] == pd.Timestamp("2026-01-01 02:00")
    assert loaded["binance_close"].iloc[0] == pytest.approx(100.0)
    assert loaded["binance_observed"].iloc[0] == 0


def test_zero_hour_censored_replay_is_excluded_from_spread_statistics():
    idx = pd.date_range("2026-01-01", periods=24 * 12, freq="h")
    high = panel(idx)
    high["hl_event_rate"] = 0.00001
    high["hl_funding_observed"] = 1
    high.iloc[24 * 7 + 1, high.columns.get_loc("hl_funding_observed")] = 0
    low = panel(idx)
    result = evaluate_window({"HIGH": high, "LOW": low}, train_days=7)
    high_row = next(row for row in result["pairs"] if row["base"] == "HIGH")
    assert high_row["active_bars"] == 1
    assert pd.isna(high_row["realized_spread_annual"])
    assert result["summary"]["measured_spread_pair_count"] == 1


def test_crossvenue_book_tops_and_basis_are_recorded():
    from scripts.crossvenue_perp_recorder import _hl_book_cost, _okx_book_top, cross_basis_bps

    okx_top = _okx_book_top({"bids": [["99.0", "1"]], "asks": [["101.0", "1"]]})
    assert okx_top["mid"] == 100.0
    hl = _hl_book_cost({"levels": [[{"px": "100.4", "sz": "1"}], [{"px": "100.6", "sz": "1"}]]}, "buy", 10.0)
    assert hl["mid"] == 100.5
    assert cross_basis_bps(okx_top["mid"], hl["mid"]) == pytest.approx(50.0)


def test_processing_okx_funding_is_not_recorded_as_settled(monkeypatch):
    import scripts.crossvenue_perp_recorder as rec

    funding = {"fundingRate": "0.001", "settFundingRate": "0.002", "settState": "processing"}
    captured = {}

    class Resp:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"universe": []}, []]

    monkeypatch.setattr(rec, "_post", lambda payload: ([{"universe": []}, []] if payload.get("type") == "metaAndAssetCtxs" else {"levels": [[{"px": "99", "sz": "1"}], [{"px": "101", "sz": "1"}]]}))
    monkeypatch.setattr(rec, "fetch_swap_instrument", lambda symbol: {"ctVal": "1"})
    monkeypatch.setattr(rec, "fetch_position_tiers", lambda symbol, td_mode: [
        {"tier": "1", "minSz": "0", "maxSz": "10", "imr": "0.02", "mmr": "0.0065", "maxLever": "50"},
        {"tier": "2", "minSz": "10.01", "maxSz": "100", "imr": "0.025", "mmr": "0.01", "maxLever": "40"},
    ])
    monkeypatch.setattr(rec, "fetch_order_book_inst", lambda *args, **kwargs: {"bids": [["99", "1"]], "asks": [["101", "1"]]})
    monkeypatch.setattr(rec, "fetch_funding_rate_snapshot", lambda symbol: funding)
    monkeypatch.setattr(rec.time, "sleep", lambda _: None)
    out = rec.collect_crossvenue_snapshot({"NVDAUSDT": "xyz:NVDA"}, 1.0, pause_secs=0.0)
    assert out["assets"][0]["okx_settled_funding_8h"] is None
    assert out["assets"][0]["okx_cross_tier_quantity"] == pytest.approx(0.01)
    assert out["assets"][0]["okx_cross_margin_tier"] == "1"
    assert out["assets"][0]["okx_cross_mmr"] == pytest.approx(0.0065)
    funding["settState"] = "settled"
    out = rec.collect_crossvenue_snapshot({"NVDAUSDT": "xyz:NVDA"}, 1.0, pause_secs=0.0)
    assert out["assets"][0]["okx_settled_funding_8h"] == 0.002
    oversized = rec.collect_crossvenue_snapshot({"NVDAUSDT": "xyz:NVDA"}, 20_000.0, pause_secs=0.0)
    assert oversized["assets"][0]["okx_cross_margin_tier"] is None
    assert oversized["assets"][0]["okx_cross_mmr"] is None
    assert "exceeds" in oversized["assets"][0]["okx_cross_tier_error"]


def test_latest_hyperliquid_funding_is_embedded(monkeypatch):
    import scripts.crossvenue_perp_recorder as rec

    monkeypatch.setattr(rec, "_post", lambda payload: [
        {"time": 1000, "fundingRate": "0.00001", "premium": "0.0002"},
        {"time": 2000, "fundingRate": "0.00002", "premium": "0.0003"},
    ] if payload.get("type") == "fundingHistory" else None)
    out = rec._latest_hl_funding("xyz:NVDA")
    assert out["hl_last_settled_funding_1h"] == pytest.approx(0.00002)
    assert out["hl_last_funding_time_ms"] == 2000
    assert out["hl_last_funding_premium"] == pytest.approx(0.0003)
