import numpy as np
import pandas as pd

from scripts.forward_margin_risk import boundary_margin_panel, decision_context_panel, forward_margin_risk, load_forward_inputs, margin_episodes


def _decision(boundary="2026-01-01 01:00:00"):
    observed = (pd.Timestamp(boundary) + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return {
        "decision_boundary": boundary,
        "ts": observed,
        "funding_forecasts": {"NVDA": {"max_leverage": 10, "metadata_available": True}},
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
