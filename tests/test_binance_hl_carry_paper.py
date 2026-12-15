import json


import numpy as np
import pandas as pd
import pytest

from scripts.binance_hl_carry_paper import (
    _binance_book_cost,
    frozen_selection_model_compatible,
    select_carry_targets,
    trailing_settled_funding_mean,
    update_binance_bstock_candles,
)


def test_trailing_funding_is_strictly_causal_at_boundary():
    ts = pd.date_range("2026-12-01", periods=4, freq="h")
    funding = pd.DataFrame({
        "time": list(ts) + [pd.Timestamp("2026-12-01 04:00:00.053")],
        "funding_rate": [1.0, 2.0, 3.0, 4.0, 100.0],
    })
    boundary = pd.Timestamp("2026-12-01 04:00:00")
    assert trailing_settled_funding_mean(funding, boundary, events=4, min_events=4) == 2.5
    assert trailing_settled_funding_mean(
        funding, pd.Timestamp("2026-12-01 04:00:01"), events=1, min_events=1
    ) == 100.0


def test_frozen_selection_reuses_initial_weights():
    model = {
        "selection_funding_hours": 336,
        "min_selection_funding_hours": 300,
        "max_active_pairs": 2,
        "freeze_after_initial_selection": True,
    }
    assert frozen_selection_model_compatible(dict(model), model)
    previous = {"AAA": 0.5, "BBB": 0.5}
    trailing = {"AAA": 0.001, "BBB": -0.001, "CCC": 0.01}
    assert select_carry_targets(
        trailing, 2, previous_weights=previous, freeze_existing=True
    ) == previous
    assert select_carry_targets(
        trailing, 2, previous_weights={}, freeze_existing=False
    ) == {"AAA": 0.5, "CCC": 0.5}


def test_binance_book_cost_uses_mid_and_reports_incomplete_depth():
    book = {
        "bids": [["99.0", "1.0"]],
        "asks": [["101.0", "0.5"], ["103.0", "0.5"]],
    }
    # Mid is 100. A $100 buy fills half at 101 and half at 103, VWAP 102.
    complete = _binance_book_cost(book, "buy", 100.0)
    assert complete["complete"] is True
    assert abs(complete["cost_bps"] - 198.0198019801982) < 1e-9
    incomplete = _binance_book_cost(book, "buy", 200.0)
    assert incomplete["complete"] is False
    assert incomplete["unfilled_notional"] > 0.0


def test_binance_cache_drops_incomplete_candle_and_does_not_persist_it(tmp_path, monkeypatch):
    base_time = pd.Timestamp("2026-12-15 00:00", tz="UTC")
    hour_ms = 3_600_000
    complete_open = int(base_time.timestamp() * 1000)
    incomplete_open = complete_open + hour_ms
    now_ms = incomplete_open + 30 * 60 * 1000
    existing = pd.DataFrame([
        [complete_open, "1", "1", "1", "1", "1", complete_open + hour_ms - 1, "1", 1, "1", "1", "0"],
        [incomplete_open, "2", "2", "2", "2", "1", incomplete_open + hour_ms - 1, "1", 1, "1", "1", "0"],
    ], columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
    ])
    cache = tmp_path / "binance"
    cache.mkdir()
    existing.to_csv(cache / "nvda_binance_1h.csv", index=False)
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return [[
                incomplete_open, "2", "2", "2", "2", "1", incomplete_open + hour_ms - 1,
                "1", 1, "1", "1", "0",
            ]]

    def fake_get(url, params=None, timeout=None):
        calls.append(params)
        return Response()

    monkeypatch.setattr("scripts.binance_hl_carry_paper.requests.get", fake_get)
    monkeypatch.setattr("scripts.binance_hl_carry_paper._now_ms", lambda: now_ms)
    out = update_binance_bstock_candles("NVDA", cache)
    assert len(out) == 1
    assert calls[0]["startTime"] == incomplete_open
    persisted = pd.read_csv(cache / "nvda_binance_1h.csv")
    assert set(persisted["open_time"]) == {complete_open}
    assert all(pd.to_numeric(persisted["close_time"]) < now_ms)


def test_binance_equity_ticker_recorder_filters_universe(monkeypatch):
    from scripts.binance_equity_metrics_recorder import fetch_binance_equity_tickers

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"tickers": [
                {
                    "symbol": "NVDAUSDT", "contract_type": "perpetual", "last": 1.0,
                    "index": 1.0, "index_basis_percentage": 0.0, "bid_ask_spread": 0.001,
                    "funding_rate": 0.006, "open_interest_usd": 10.0, "h24_volume": 2.0,
                    "last_traded": 1, "converted_volume": {"usd": 20.0}, "extra": "drop",
                },
                {"symbol": "BTCUSDT", "contract_type": "perpetual"},
            ]}

    monkeypatch.setattr("scripts.binance_equity_metrics_recorder.requests.get", lambda *a, **k: Response())
    snap = fetch_binance_equity_tickers(["NVDAUSDT"])
    assert len(snap["assets"]) == 1
    row = snap["assets"][0]
    assert row["symbol"] == "NVDAUSDT"
    assert row["h24_volume_usd"] == 20.0
    assert "extra" not in row


def test_samevenue_fixed_quantity_accounting_and_funding_notional():
    import numpy as np
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-10-01", periods=2, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 110.0], "perp": [100.0, 102.0], "fund": [0.0, 0.01]}, index=idx)
    out = fixed_quantity_step_returns(panel)
    assert np.isclose(out["price_ret"].iloc[1], 0.08)
    assert np.isclose(out["funding_ret"].iloc[1], 0.01)
    assert out["funding_ret"].iloc[0] == 0.0


def test_binance_corporate_action_text_and_symbol_extraction():
    from scripts.binance_corporate_action_recorder import extract_rich_text, relevant_title, tracked_symbols

    body = {"node": "root", "child": [
        {"node": "element", "child": [{"node": "text", "text": "SNDKB holders receive a dividend."}]},
        {"node": "element", "child": [{"node": "text", "text": "GOOGLUSDT and SNDKBUSDT funding is adjusted."}]},
    ]}
    text = extract_rich_text(body)
    assert "SNDKB holders" in text
    assert relevant_title("Binance Will Support Sandisk 8-for-1 Forward Stock Split via bStocks")
    assert tracked_symbols(text) == ["GOOGL", "SNDK"]


def test_desired_panel_uses_immutable_observation_time_not_grid_lag():
    from scripts.binance_hl_carry_paper import desired_panel_from_decisions

    idx = pd.date_range("2026-12-15 00:00", periods=4, freq="h")
    rec = {
        "decision_boundary": "2026-12-15T00:00:00",
        "ts": "2026-12-15T00:28:00+00:00",
        "weights": {"NVDA": 0.125},
    }
    desired = desired_panel_from_decisions([rec], idx, "NVDA")
    assert desired.iloc[0] == 0.0
    assert desired.loc[pd.Timestamp("2026-12-15 01:00")] == 0.125

    exact = dict(rec)
    exact["ts"] = "2026-12-15T01:00:00+00:00"
    desired = desired_panel_from_decisions([exact], idx, "NVDA")
    assert desired.loc[pd.Timestamp("2026-12-15 01:00")] == 0.0
    assert desired.loc[pd.Timestamp("2026-12-15 02:00")] == 0.125



def test_desired_panel_can_replay_ex_ante_liquidity_shadow_weights():
    from scripts.binance_hl_carry_paper import desired_panel_from_decisions

    idx = pd.date_range("2026-12-15 00:00", periods=3, freq="h")
    rec = {
        "decision_boundary": "2026-12-15T00:00:00",
        "ts": "2026-12-15T00:10:00+00:00",
        "weights": {"NVDA": 0.125, "TSLA": 0.0},
        "liquidity_shadow": {"weights": {"NVDA": 0.0, "TSLA": 0.125}},
    }
    primary = desired_panel_from_decisions([rec], idx, "TSLA")
    shadow = desired_panel_from_decisions([rec], idx, "TSLA", "liquidity_shadow")
    assert float(primary.sum()) == 0.0
    assert shadow.loc[pd.Timestamp("2026-12-15 01:00")] == 0.125


def test_binance_split_events_adjust_prices_as_unit_rebase(tmp_path):
    import numpy as np
    from scripts.validate_binance_samevenue_carry import adjust_for_splits, load_split_events

    path = tmp_path / "actions.jsonl"
    path.write_text(json.dumps({
        "code": "x", "title": "Binance Will Support Sandisk Corporation (SNDK) 8-for-1 Forward Stock Split via bStocks",
        "text": "Users with SNDKB holdings at the time of the snapshot at 2026-11-20 01:00 (UTC) will be eligible.",
    }) + "\n")
    events = load_split_events(path)
    assert events["SNDK"][0]["ratio_new_per_old"] == 8.0
    idx = pd.date_range("2026-11-20 00:00", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [800.0, 800.0, 100.0], "perp": [800.0, 800.0, 100.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    adjusted = adjust_for_splits(panel, "SNDK", events)
    assert np.isclose(adjusted["spot"].iloc[0], 100.0)
    assert np.isclose(adjusted["spot"].iloc[2], 100.0)


def test_revised_split_notice_dedupes_same_economic_event(tmp_path):
    from scripts.validate_binance_samevenue_carry import load_split_events

    row = {
        "code": "x", "title": "Binance Will Support Sandisk Corporation (SNDK) 8-for-1 Forward Stock Split via bStocks",
        "text": "Users with SNDKB holdings at the time of the snapshot at 2026-11-20 01:00 (UTC) will be eligible.",
    }
    path = tmp_path / "actions.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, code="revised")) + "\n")
    events = load_split_events(path)
    assert len(events["SNDK"]) == 1


def test_portfolio_margin_control_scenario_initial_leverage():
    import numpy as np
    from scripts.validate_binance_portfolio_margin import simulate_portfolio_margin_controls

    idx = pd.date_range("2026-10-16", periods=2, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0], "perp": [100.0, 100.0], "fund": [0.0, 0.0]}, index=idx)
    out = simulate_portfolio_margin_controls({"NVDA": panel}, idx, ["NVDA"], idx[0], 0.3)
    assert np.isclose(out["max_effective_leverage_abs"], 0.7 / 0.3)
    assert out["restricted_fraction_abs"] == 1.0
    out = simulate_portfolio_margin_controls({"NVDA": panel}, idx, ["NVDA"], idx[0], 0.3, external_cash_fraction=0.5)
    assert out["restricted_fraction_abs"] == 0.0


def test_portfolio_margin_control_scenario_uses_equal_unit_short_quantity():
    import numpy as np
    from scripts.validate_binance_portfolio_margin import simulate_portfolio_margin_controls

    idx = pd.date_range("2026-10-16", periods=2, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0], "perp": [200.0, 200.0], "fund": [0.0, 0.0]}, index=idx)
    out = simulate_portfolio_margin_controls({"NVDA": panel}, idx, ["NVDA"], idx[0], 0.3)
    assert np.isclose(out["max_effective_leverage_abs"], 1.7 / 0.3)


def test_corporate_action_warnings_are_causal_and_title_scoped(tmp_path):
    from datetime import datetime, timezone
    from scripts.binance_hl_carry_paper import corporate_action_warnings

    path = tmp_path / "actions.jsonl"
    rows = [
        {"code": "past", "published_at": "2026-12-01T00:00:00+00:00", "symbols": ["NVDA"], "title": "NVIDIA Corporation (NVDA) cash dividend"},
        {"code": "future", "published_at": "2026-12-03T00:00:00+00:00", "symbols": ["NVDA"], "title": "NVIDIA Corporation (NVDA) cash dividend"},
        {"code": "snxx", "published_at": "2026-12-01T00:00:00+00:00", "symbols": ["SNDK", "SNXX"], "title": "Tradr 2X Long SNDK ETF (SNXX) reverse split"},
    ]
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    warnings = corporate_action_warnings(path, ["NVDA", "SNDK"], datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert [x["article_code"] for x in warnings] == ["past"]


def test_margin_union_grid_preserves_funding_when_other_pair_gapped():
    import numpy as np
    from scripts.validate_binance_portfolio_margin import simulate_portfolio_margin_controls

    idx_a = pd.date_range("2026-10-16", periods=3, freq="h")
    idx_b = idx_a.delete(1)
    a = pd.DataFrame({"spot": [100.0, 100.0, 100.0], "perp": [100.0, 100.0, 100.0], "fund": [0.0, 0.1, 0.0]}, index=idx_a)
    b = pd.DataFrame({"spot": [100.0, 100.0], "perp": [100.0, 100.0], "fund": [0.0, 0.0]}, index=idx_b)
    common = idx_a.union(idx_b)
    out = simulate_portfolio_margin_controls({"A": a, "B": b}, common, ["A", "B"], idx_a[0], 0.3)
    assert 0.0 < out["restricted_fraction_abs"] < 1.0


def test_margin_first_restriction_is_reported_at_candle_close():
    from scripts.validate_binance_portfolio_margin import simulate_portfolio_margin_controls

    idx = pd.date_range("2026-10-16", periods=2, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0], "perp": [100.0, 100.0], "fund": [0.0, 0.0]}, index=idx)
    out = simulate_portfolio_margin_controls({"NVDA": panel}, idx, ["NVDA"], idx[0], 0.3)
    assert out["first_restricted_abs"] == "2026-10-16 01:00:00"


def test_margin_validator_rejects_missing_training_window(monkeypatch, tmp_path):
    import scripts.validate_binance_portfolio_margin as margin_validation

    idx = pd.date_range("2026-11-01", periods=3, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    monkeypatch.setattr(margin_validation, "load_panels", lambda root, symbols: ({"NVDA": panel}, idx))
    try:
        margin_validation.run(tmp_path)
    except RuntimeError as exc:
        assert "no eligible training" in str(exc)
    else:
        raise AssertionError("run should reject missing training data")


def test_margin_nonpositive_equity_is_strict_json_safe():
    from scripts.validate_binance_portfolio_margin import simulate_portfolio_margin_controls

    idx = pd.date_range("2026-10-16", periods=2, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0], "perp": [100.0, 10000.0], "fund": [0.0, 0.0]}, index=idx)
    out = simulate_portfolio_margin_controls({"NVDA": panel}, idx, ["NVDA"], idx[0], 0.3)
    assert out["nonpositive_equity_seen"] is True
    assert out["max_effective_leverage_abs"] is None
    json.dumps(out, allow_nan=False)


def test_editorial_parentheses_do_not_suppress_action_warning(tmp_path):
    from datetime import datetime, timezone
    from scripts.binance_hl_carry_paper import corporate_action_warnings

    path = tmp_path / "actions.jsonl"
    path.write_text(json.dumps({
        "code": "update", "published_at": "2026-12-01T00:00:00+00:00",
        "symbols": ["NVDA"], "title": "(Update) NVIDIA Corporation NVDA cash dividend",
    }) + "\n")
    warnings = corporate_action_warnings(path, ["NVDA"], datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert [x["article_code"] for x in warnings] == ["update"]


def test_binance_funding_reconstruction_uses_linear_time_weights():
    from scripts.download_binance_premium_index import reconstruct_funding_from_premium

    idx = pd.date_range("2026-10-01 00:00", periods=10 * 60, freq="min")
    premium = pd.DataFrame({
        "open": np.linspace(0.0, 0.001, len(idx)),
        "high": np.linspace(0.0, 0.001, len(idx)),
        "low": np.linspace(0.0, 0.001, len(idx)),
        "close": np.linspace(0.0, 0.001, len(idx)),
        "count": 12,
    }, index=idx)
    out = reconstruct_funding_from_premium(premium, interval_hours=8)
    row = out[out["calc_time"] == int(pd.Timestamp("2026-10-01 08:00").timestamp() * 1000)].iloc[0]
    win = premium[(premium.index < pd.Timestamp("2026-10-01 08:00")) & (premium.index >= pd.Timestamp("2026-10-01 00:00"))]
    x = win["close"].to_numpy(float)
    w = np.arange(1, len(x) + 1, dtype=float)
    expected = float(np.dot(x, w) / w.sum())
    assert np.isclose(row["average_premium_index"], expected)
    assert row["coverage"] == 1.0


def test_continuing_carry_preserves_original_hedge_quantities():
    from scripts.validate_binance_samevenue_carry import evaluate_static_carry

    idx = pd.date_range("2026-10-16", periods=4, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 110.0, 121.0, 133.1], "perp": [100.0, 100.0, 100.0, 100.0], "fund": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    out = evaluate_static_carry(
        {"NVDA": panel}, idx, ["NVDA"], idx[1], None, 0.0,
        charge_cost=False, quantity_start=idx[0],
    )
    # Original quantity is 1/100. All post-entry hourly moves contribute their
    # absolute dollar PnL relative to initial pair notional (0.10+0.11+0.121),
    # rather than being divided by a reset month-start notional.
    assert np.isclose(out["pairs"]["NVDA"]["price"], 0.331)


def test_recorded_funding_takes_precedence_over_overlap_estimates():
    from scripts.validate_binance_samevenue_carry import merge_recorded_and_reconstructed_funding

    recorded = pd.DataFrame({"calc_time": [1_700_000_000_000], "last_funding_rate": [0.001]})
    estimated = pd.DataFrame({
        "calc_time": [1_700_000_000_000, 1_700_000_028_800_000],
        "last_funding_rate": [0.002, 0.003],
    })
    merged = merge_recorded_and_reconstructed_funding(recorded, estimated).sort_values("calc_time")
    assert merged["last_funding_rate"].tolist() == [0.001, 0.003]


def test_monthly_archive_refresh_preserves_daily_tail_rows():
    from scripts.download_binance_equity_futures import merge_existing_archive

    existing = pd.DataFrame({"open_time": [1, 2, 99], "close": [10.0, 20.0, 99.0]})
    downloaded = pd.DataFrame({"open_time": [1, 2], "close": [10.5, 20.5]})
    merged = merge_existing_archive(existing, downloaded)
    assert merged["open_time"].tolist() == [1, 2, 99]
    assert merged["close"].tolist() == [10.5, 20.5, 99.0]


def test_premium_reconstruction_includes_final_midnight_settlement():
    from scripts.download_binance_premium_index import reconstruct_funding_from_premium

    idx = pd.date_range("2026-12-13 16:00", periods=8 * 60, freq="min")
    premium = pd.DataFrame({"open": 0.001, "high": 0.001, "low": 0.001, "close": 0.001, "count": 12}, index=idx)
    out = reconstruct_funding_from_premium(premium, min_coverage=1.0)
    assert pd.to_datetime(out["calc_time"], unit="ms").iloc[-1] == pd.Timestamp("2026-12-14 00:00")


def test_premium_validation_allows_undefined_constant_correlation(tmp_path):
    from scripts.validate_binance_premium_reconstruction import validate_symbol

    root = tmp_path
    (root / "binance_equity_futures").mkdir()
    (root / "binance_equity_funding_reconstructed").mkdir()
    row = {"calc_time": [1_700_000_000_000], "last_funding_rate": [0.001]}
    pd.DataFrame(row).to_csv(root / "binance_equity_futures" / "nvdausdt_funding.csv", index=False)
    recon_row = {**row, "average_premium_index": [0.001], "coverage": [1.0]}
    pd.DataFrame(recon_row).to_csv(root / "binance_equity_funding_reconstructed" / "nvdausdt_funding_reconstructed.csv", index=False)
    out = validate_symbol(root, "NVDAUSDT")
    assert out["correlation"] is None
    assert out["mae_bp"] == 0.0


def test_carry_loader_rejects_missing_funding_history(tmp_path):
    from scripts.validate_binance_samevenue_carry import load_pair

    idx = pd.date_range("2026-10-01", periods=2, freq="h")
    (tmp_path / "binance_bstock_candles").mkdir()
    (tmp_path / "binance_equity_futures").mkdir()
    pd.DataFrame({"date": idx, "close": [100.0, 101.0]}).to_csv(tmp_path / "binance_bstock_candles" / "testbusdt_1h.csv", index=False)
    pd.DataFrame({"open_time": (idx.astype("int64") // 10**6).astype(int), "close": [100.0, 101.0]}).to_csv(tmp_path / "binance_equity_futures" / "testusdt_1h.csv", index=False)
    try:
        load_pair(tmp_path, "TEST")
    except RuntimeError as exc:
        assert "no recorded or reconstructed funding" in str(exc)
    else:
        raise AssertionError("missing funding was silently treated as zero")


def test_carry_loader_floors_settlement_timestamp_jitter(tmp_path):
    from scripts.validate_binance_samevenue_carry import load_pair

    idx = pd.date_range("2026-10-01 00:00", periods=2, freq="h")
    (tmp_path / "binance_bstock_candles").mkdir()
    (tmp_path / "binance_equity_futures").mkdir()
    pd.DataFrame({"date": idx, "close": [100.0, 101.0]}).to_csv(tmp_path / "binance_bstock_candles" / "testbusdt_1h.csv", index=False)
    open_ms = (idx.astype("int64") // 10**6).astype(int)
    pd.DataFrame({"open_time": open_ms, "close": [100.0, 101.0]}).to_csv(tmp_path / "binance_equity_futures" / "testusdt_1h.csv", index=False)
    settlement_ms = int(pd.Timestamp("2026-10-01 01:00:00.250").timestamp() * 1000)
    pd.DataFrame({"calc_time": [settlement_ms], "last_funding_rate": [0.01]}).to_csv(tmp_path / "binance_equity_futures" / "testusdt_funding.csv", index=False)
    panel, _ = load_pair(tmp_path, "TEST")
    assert panel.iloc[1]["fund"] == 0.01


def test_carry_evaluation_includes_opening_hour_and_zero_drawdown_baseline():
    from scripts.validate_binance_samevenue_carry import evaluate_static_carry

    idx = pd.date_range("2026-10-16", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 99.0, 98.0], "perp": [100.0, 100.0, 100.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    out = evaluate_static_carry({"NVDA": panel}, idx, ["NVDA"], idx[0], None, 0.0, charge_cost=False)
    assert np.isclose(out["pairs"]["NVDA"]["max_drawdown"], 0.02)
    assert np.isclose(out["days"], 2.0 / 24.0)



def test_rising_carry_window_has_zero_not_negative_drawdown():
    from scripts.validate_binance_samevenue_carry import evaluate_static_carry

    idx = pd.date_range("2026-10-16", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 101.0, 102.01], "perp": [100.0, 100.0, 100.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    out = evaluate_static_carry({"NVDA": panel}, idx, ["NVDA"], idx[0], None, 0.0, charge_cost=False)
    assert out["pairs"]["NVDA"]["max_drawdown"] == 0.0


def test_dynamic_carry_trailing_funding_uses_only_settlement_events():
    from scripts.validate_binance_dynamic_carry import causal_trailing_funding_ann

    idx = pd.date_range("2026-10-01", periods=73, freq="h")
    fund = np.zeros(len(idx))
    fund[::8] = 0.0001
    panel = pd.DataFrame({"fund": fund}, index=idx)
    trailing = causal_trailing_funding_ann(panel, window_hours=72, min_events=6)
    assert np.isclose(trailing.iloc[-1], 0.0001 * 3.0 * 365.0)


def test_dynamic_carry_hysteresis_enters_next_bar_and_respects_min_hold():
    from scripts.validate_binance_dynamic_carry import gated_active_mask

    idx = pd.date_range("2026-10-01", periods=8, freq="h")
    trailing = pd.Series([np.nan, 0.20, 0.20, 0.20, 0.01, 0.01, 0.01, 0.01], index=idx)
    active = gated_active_mask(trailing, enter_ann=0.15, exit_ann=0.05, min_hold_hours=3)
    assert active.tolist() == [False, False, True, True, True, False, False, False]


def test_dynamic_segments_use_pre_entry_close_as_quantity_baseline():
    from scripts.validate_binance_dynamic_carry import segment_step_returns

    idx = pd.date_range("2026-10-16", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 110.0, 121.0], "perp": [100.0, 100.0, 100.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    active = pd.Series([False, True, True], index=idx)
    step, detail = segment_step_returns(panel, active, 0.0)
    assert np.isclose(detail["price"], 0.21)
    assert np.isclose(step.sum(), 0.21)


def test_carry_loader_marks_zero_rate_settlements_as_events(tmp_path):
    from scripts.validate_binance_samevenue_carry import load_pair

    idx = pd.date_range("2026-10-01 00:00", periods=2, freq="h")
    (tmp_path / "binance_bstock_candles").mkdir()
    (tmp_path / "binance_equity_futures").mkdir()
    pd.DataFrame({"date": idx, "close": [100.0, 101.0]}).to_csv(tmp_path / "binance_bstock_candles" / "testbusdt_1h.csv", index=False)
    pd.DataFrame({"open_time": (idx.astype("int64") // 10**6).astype(int), "close": [100.0, 101.0]}).to_csv(tmp_path / "binance_equity_futures" / "testusdt_1h.csv", index=False)
    settlement_ms = int(pd.Timestamp("2026-10-01 01:00").timestamp() * 1000)
    pd.DataFrame({"calc_time": [settlement_ms], "last_funding_rate": [0.0]}).to_csv(tmp_path / "binance_equity_futures" / "testusdt_funding.csv", index=False)
    panel, _ = load_pair(tmp_path, "TEST")
    assert panel.iloc[1]["fund"] == 0.0
    assert panel.iloc[1]["fund_event"] == 0.0


def test_dynamic_carry_min_hold_uses_elapsed_hours_across_gaps():
    from scripts.validate_binance_dynamic_carry import gated_active_mask

    idx = pd.to_datetime(["2026-10-01 00:00", "2026-10-01 01:00", "2026-10-01 02:00", "2026-10-01 04:00", "2026-10-01 05:00"])
    trailing = pd.Series([np.nan, 0.20, 0.20, 0.01, 0.01], index=idx)
    active = gated_active_mask(trailing, enter_ann=0.15, exit_ann=0.05, min_hold_hours=3)
    assert active.tolist() == [False, False, True, True, False]


def test_dynamic_trailing_window_excludes_events_older_than_72_hours():
    from scripts.validate_binance_dynamic_carry import causal_trailing_funding_ann

    times = pd.date_range("2026-10-01", periods=90, freq="h")
    events = pd.Series(np.nan, index=times)
    events.iloc[0] = 0.01
    events.iloc[80] = 0.0001
    panel = pd.DataFrame({"fund_event": events}, index=times)
    trailing = causal_trailing_funding_ann(panel, window_hours=72, min_events=1)
    assert trailing.iloc[71] == 0.01 * 3.0 * 365.0
    assert not np.isfinite(trailing.iloc[79])
    assert trailing.iloc[80] == 0.0001 * 3.0 * 365.0


def test_dynamic_validation_uses_pre_start_funding_for_initial_signal():
    from scripts.validate_binance_dynamic_carry import evaluate_dynamic_strategy

    idx = pd.date_range("2026-10-01", periods=24 * 20, freq="h")
    fund_event = pd.Series(np.nan, index=idx)
    fund_event.iloc[::8] = 0.0003
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0, "fund_event": fund_event}, index=idx)
    start = idx[24 * 10]
    out = evaluate_dynamic_strategy(
        {"NVDA": panel}, idx, start, None, 0.0,
        enter_ann=0.15, exit_ann=0.05, min_hold_hours=24 * 7,
    )
    assert out["pairs"]["NVDA"]["active_fraction"] > 0.95
    assert out["pairs"]["NVDA"]["roundtrips"] == 1


def test_funding_persistence_rows_are_causal():
    from scripts.validate_binance_funding_persistence import event_prediction_rows

    times = pd.date_range("2026-10-01", periods=20, freq="8h")
    rates = np.arange(1, 21, dtype=float) * 0.0001
    funding = pd.DataFrame({"time": times, "funding_rate": rates})
    rows = event_prediction_rows({"NVDA": funding})
    first = rows.iloc[0]
    assert np.isclose(first["past_72h_ann"], rates[:9].mean() * 3.0 * 365.0)
    assert np.isclose(first["future_24h_ann"], rates[9:12].mean() * 3.0 * 365.0)


def test_static_carry_reindex_keeps_non_settlement_price_candles():
    from scripts.validate_binance_samevenue_carry import evaluate_static_carry

    idx = pd.date_range("2026-10-16", periods=3, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 101.0, 102.0], "perp": [100.0, 100.0, 100.0],
        "fund": [0.0, 0.0, 0.0], "fund_event": [np.nan, np.nan, np.nan],
    }, index=idx)
    out = evaluate_static_carry({"NVDA": panel}, idx, ["NVDA"], idx[0], None, 0.0, charge_cost=False)
    assert np.isclose(out["pairs"]["NVDA"]["price"], 0.02)


def test_dynamic_trailing_uses_exact_zero_and_gap_settlement_events():
    from scripts.validate_binance_dynamic_carry import causal_trailing_funding_ann_from_events

    times = pd.to_datetime(["2026-10-01 00:00", "2026-10-01 08:00", "2026-10-01 16:00"])
    funding = pd.DataFrame({"time": times, "funding_rate": [0.0, 0.001, 0.001]})
    idx = pd.date_range("2026-10-01 16:00", periods=2, freq="h")
    trailing = causal_trailing_funding_ann_from_events(funding, idx, window_hours=72, min_events=3)
    assert np.isclose(trailing.iloc[0], (0.0 + 0.001 + 0.001) / 3.0 * 3.0 * 365.0)


def test_persistence_correlation_helper_serializes_nan_as_none():
    from scripts.validate_binance_funding_persistence import finite_or_none

    assert finite_or_none(np.nan) is None
    assert finite_or_none(0.25) == 0.25


def test_fixed_quantity_carry_charges_dividend_withholding_leakage():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0, 100.0], "perp": [100.0, 100.0, 100.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    event = {"cash_amount_usd": 0.25, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event])
    # Quantity is 0.01 units per unit of pair notional. The gross dividend cancels
    # between the long bStock and short-perp special adjustment; the 30% withholding
    # fraction does not: 0.25 * 0.01 * 0.30 = 0.00075.
    assert np.isclose(out["dividend_ret"].sum(), -0.00075)


def test_dividend_loader_uses_prior_day_20et_special_funding(tmp_path):
    from scripts.validate_binance_samevenue_carry import load_dividend_events

    path = tmp_path / "dividends.jsonl"
    path.write_text('{"symbol":"NVDA","ex_date":"2026-12-02","cash_amount_usd":0.25}\n')
    events = load_dividend_events(path)
    assert events["NVDA"][0]["special_funding_time"] == "2026-12-02T01:00:00"


def test_dividend_cashflows_use_separate_spot_and_perp_quantities():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0, 100.0], "perp": [200.0, 200.0, 200.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    event = {"symbol": "NVDA", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event])
    # The hedge fixes 0.01 units on both legs even when the perp trades at a
    # different price: spot receives 70% net and the same 0.01 perp units pay gross.
    assert np.isclose(out["dividend_ret"].sum(), 0.007 - 0.010)


def test_leveraged_etf_dividend_adjustment_is_not_charged():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=3, freq="h")
    panel = pd.DataFrame({"spot": [100.0, 100.0, 100.0], "perp": [100.0, 100.0, 100.0], "fund": [0.0, 0.0, 0.0]}, index=idx)
    event = {"symbol": "SOXL", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event])
    assert out["dividend_ret"].sum() == 0.0


def test_dividend_archive_refresh_merges_historical_and_fetched_rows(tmp_path):
    from datetime import datetime, timezone
    from scripts.binance_hl_carry_paper import refresh_dividend_archive

    path = tmp_path / "dividends.jsonl"
    old = {"symbol": "NVDA", "ex_date": "2026-12-02", "cash_amount_usd": 0.25}
    new = {"symbol": "GOOGL", "ex_date": "2026-12-08", "cash_amount_usd": 0.20}

    def fake_fetch(symbol, start, end):
        return [new] if symbol == "GOOGL" else []

    out = refresh_dividend_archive(path, ["NVDA", "GOOGL"], datetime(2026, 12, 15, tzinfo=timezone.utc), fetcher=fake_fetch)
    assert out["refreshed"] is True
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows == [new]

    path.write_text(json.dumps(old) + "\n")
    import os
    os.utime(path, (0, 0))
    out = refresh_dividend_archive(path, ["NVDA", "GOOGL"], datetime(2026, 12, 15, tzinfo=timezone.utc), fetcher=fake_fetch)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows == [old, new]


def test_dividend_refresh_revised_amount_replaces_old_row(tmp_path):
    from scripts.binance_hl_carry_paper import merge_dividend_rows

    old = {"symbol": "NVDA", "ex_date": "2026-12-02", "cash_amount_usd": 0.25}
    revised = {"symbol": "NVDA", "ex_date": "2026-12-02", "cash_amount_usd": 0.30}
    rows = merge_dividend_rows([old], [revised])
    assert rows == [revised]


def test_hl_book_cost_reports_filled_and_unfilled_depth():
    from scripts.crossvenue_perp_recorder import _hl_book_cost

    book = {"levels": [
        [{"px": "99.0", "sz": "1.0"}],
        [{"px": "101.0", "sz": "1.0"}],
    ]}
    out = _hl_book_cost(book, "sell", 150.0)
    assert out["complete"] is False
    assert out["filled_notional"] == 99.0
    assert out["unfilled_notional"] == 51.0


def test_liquidity_recorder_preserves_partial_depth_as_unknown_cost():
    from scripts.binance_hl_liquidity_recorder import combined_two_leg_cost

    assert combined_two_leg_cost(None, 3.0) is None
    assert combined_two_leg_cost(2.0, None) is None
    assert combined_two_leg_cost(2.0, 3.0) == 5.0


def test_indexed_bstock_collateral_rates_match_public_margin_tiers():
    from scripts.validate_binance_portfolio_margin import collateral_rate_map

    rates = collateral_rate_map(["QQQ", "CRCL", "INTC", "NVDA", "SOXS"])
    assert rates["QQQ"] == 0.70
    assert rates["CRCL"] == 0.60
    assert rates["NVDA"] == 0.60
    assert rates["INTC"] == 0.50
    assert rates["SOXS"] == 0.50


def test_crossvenue_shadow_excludes_isolated_margin_and_expensive_books():
    from scripts.binance_hl_carry_paper import select_liquidity_margin_shadow_targets

    trailing = {"A": 0.01, "B": 0.009, "C": 0.008, "D": 0.007}
    liquidity = {
        "A": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 8.0},
        "B": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 5.0},
        "C": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 30.0},
        "D": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 7.0},
    }
    forecasts = {
        "A": {"metadata_available": True, "only_isolated": False},
        "B": {"metadata_available": True, "only_isolated": True},
        "C": {"metadata_available": True, "only_isolated": False},
        "D": {"metadata_available": True, "only_isolated": False},
    }
    assert select_liquidity_margin_shadow_targets(trailing, liquidity, forecasts, 2, 25.0, True) == {"A": 0.5, "D": 0.5}


def test_crossvenue_shadow_fails_closed_when_margin_metadata_is_missing():
    from scripts.binance_hl_carry_paper import select_liquidity_margin_shadow_targets

    trailing = {"A": 0.01, "B": 0.009}
    liquidity = {
        "A": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 5.0},
        "B": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 5.0},
    }
    forecasts = {"A": {"only_isolated": False}, "B": {"metadata_available": True, "only_isolated": False}}
    assert select_liquidity_margin_shadow_targets(trailing, liquidity, forecasts, 2, 25.0, True) == {"B": 0.5}


def test_us_equity_offhours_mask_covers_friday_close_to_sunday_open_et():
    from scripts.download_binance_premium_index import us_equity_offhours_mask

    idx = pd.to_datetime([
        "2026-12-04 20:00",  # Friday 15:00 ET, still in the weekly trading cycle
        "2026-12-05 01:00",  # Friday 20:00 ET, weekend off-hours begin
        "2026-12-06 12:00",  # Saturday
        "2026-12-14 00:30",  # Sunday 19:30 ET, still off-hours
        "2026-12-14 01:00",  # Sunday 20:00 ET, weekly cycle resumes
    ])
    assert list(us_equity_offhours_mask(idx)) == [False, True, True, True, False]


def test_premium_reconstruction_does_not_apply_equity_weekend_rule_by_default():
    from scripts.download_binance_premium_index import reconstruct_funding_from_premium

    idx = pd.date_range("2026-12-05 16:00", periods=8 * 60, freq="min")  # Saturday UTC
    premium = pd.DataFrame({"open": 0.001, "high": 0.001, "low": 0.001, "close": 0.001, "count": 1}, index=idx)
    generic = reconstruct_funding_from_premium(premium)
    equity = reconstruct_funding_from_premium(premium, apply_tradfi_offhours_coefficient=True)
    assert float(generic["average_premium_index"].iloc[0]) == 0.001
    assert float(equity["average_premium_index"].iloc[0]) == 0.0005


def test_known_tradfi_equity_defaults_to_offhours_but_crypto_does_not():
    from scripts.download_binance_premium_index import default_us_equity_tradfi

    assert default_us_equity_tradfi("NVDAUSDT")
    assert not default_us_equity_tradfi("BTCUSDT")


def test_binance_metrics_archive_parser_types_rows():
    import io

    from scripts.download_binance_equity_metrics import parse_metrics_csv

    raw = io.StringIO(
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-11-01 01:05:00,NVDAUSDT,327300.46,66936217.07,3.49,1.73,3.10,67.69\n"
    )
    row = parse_metrics_csv(raw).iloc[0]
    assert row["create_time"] == pd.Timestamp("2026-11-01 01:05:00")
    assert row["sum_open_interest"] == 327300.46


def test_coingecko_rwa_classification_distinguishes_equity_and_crypto(monkeypatch):
    import scripts.download_binance_premium_index as dpi

    class Resp:
        def raise_for_status(self):
            pass
        def json(self):
            return {"tickers": [
                {"symbol": "SPYUSDT", "rwa_id": "spdr-s-p-500-etf-trust"},
                {"symbol": "BTCUSDT", "rwa_id": None},
            ]}
    monkeypatch.setattr(dpi.requests, "get", lambda *a, **k: Resp())
    assert dpi.fetch_binance_rwa_symbols() == {"SPYUSDT"}


def test_full_history_cohort_requires_start_and_rows():
    from scripts.validate_binance_expanded_carry import full_history_cohort

    idx = pd.date_range("2026-10-01", periods=1401, freq="h")
    panels = {
        "A": pd.DataFrame({"x": 1.0}, index=idx),
        "B": pd.DataFrame({"x": 1.0}, index=idx[100:]),
        "C": pd.DataFrame({"x": 1.0}, index=idx[:1400]),
    }
    assert full_history_cohort(panels, pd.Timestamp("2026-10-01"), 1400) == ["A", "C"]


def test_cross_sectional_spearman_requires_cross_symbol_variation():
    from scripts.validate_binance_positioning_funding import cross_sectional_spearman

    df = pd.DataFrame({
        "settlement": [pd.Timestamp("2026-01-01")] * 8,
        "x": [1, 2, 3, 4, 5, 6, 7, 8],
        "y": [2, 1, 4, 3, 6, 5, 8, 7],
    })
    mean, se, n = cross_sectional_spearman(df, "x", "y")
    assert n == 1 and mean > 0.9 and se == 0.0


def test_special_dividend_notice_parser_applies_amount_updates():
    from scripts.parse_binance_special_dividends import parse_special_dividend_notices

    first_text = (
        "TradFi Perps Total Capital Gains Estimates (USD) Dividend Estimates (USD) "
        "Total Estimated Dividend Amount (USD) EWYUSDT 10.0900 2.3720 12.4620 "
        "2026-12-14 20:00 Special Dividend Funding is executed immediately right after standard funding."
    )
    update_text = (
        "TradFi Perps Total Capital Gains Estimates (USD) Dividend Estimates (USD) "
        "Total Estimated Dividend Amount (USD) EWYUSDT 10.0998 5.9818 16.0816"
    )
    rows = [
        {"publish_ts": 1, "id": 1, "published_at": "a", "title": "Notice", "text": first_text},
        {"publish_ts": 2, "id": 2, "published_at": "b", "title": "Updated Notice", "text": update_text},
    ]
    events = parse_special_dividend_notices(rows)
    assert len(events) == 1
    assert events[0]["symbol"] == "EWY"
    assert events[0]["cash_amount_usd"] == 16.0816
    assert events[0]["process_time_utc"] == "2026-12-15 01:00:00"
    assert events[0]["source_announcement_id"] == 2


def test_merged_dividend_maps_dedupe_same_symbol_ex_date():
    from scripts.validate_binance_samevenue_carry import merge_dividend_event_maps

    yahoo = {"EWY": [{"symbol": "EWY", "ex_date": "2026-12-15", "cash_amount_usd": 2.0}]}
    binance = {"EWY": [{"symbol": "EWY", "ex_date": "2026-12-15", "cash_amount_usd": 16.0816, "event_type": "binance_special_dividend_funding"}]}
    merged = merge_dividend_event_maps(yahoo, binance)
    assert len(merged["EWY"]) == 1
    assert merged["EWY"][0]["cash_amount_usd"] == 16.0816


def test_normalize_usdt_symbol_preserves_usdc_contracts():
    from scripts.download_binance_premium_index import normalize_usdt_symbol

    assert normalize_usdt_symbol("BTC") == "BTCUSDT"
    assert normalize_usdt_symbol("BTCUSDT") == "BTCUSDT"
    assert normalize_usdt_symbol("BTCUSDC") == "BTCUSDC"


def test_samevenue_forward_entry_uses_post_write_boundary():
    from scripts.replay_binance_samevenue_forward import first_executable_boundary

    idx = pd.date_range("2026-12-15 03:00", periods=3, freq="h")
    assert first_executable_boundary(idx, {"created_utc": "2026-12-15T03:59:00"}) == pd.Timestamp("2026-12-15 04:00")
    assert first_executable_boundary(idx, {"created_utc": "2026-12-15T04:00:00"}) == pd.Timestamp("2026-12-15 05:00")


def test_samevenue_forward_static_replay_excludes_entry_settlement_and_charges_cost():
    import pytest

    from scripts.replay_binance_samevenue_forward import replay_static_portfolio

    idx = pd.date_range("2026-12-15 03:00", periods=4, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "spot_open": 100.0, "perp_open": 100.0, "fund": [0.0, 0.01, 0.01, 0.0]}, index=idx)
    result = replay_static_portfolio(
        {"A": panel}, {"A": 1.0}, {"created_utc": "2026-12-15T03:59:00"}, {}, {}, financing_annual_rate=0.0
    )
    assert result["funding_pnl"] == pytest.approx(0.01)
    assert result["cost_pnl"] == pytest.approx(-0.0028)
    assert result["total_return"] == pytest.approx(0.0072)


def test_samevenue_forward_entry_sizes_from_prior_boundary_close_not_future_fill():
    import pytest

    from scripts.replay_binance_samevenue_forward import replay_static_portfolio

    idx = pd.date_range("2026-12-15 03:00", periods=3, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 200.0, 220.0],
        "perp": [100.0, 100.0, 100.0],
        "spot_open": [100.0, 150.0, 200.0],
        "perp_open": [100.0, 100.0, 100.0],
        "fund": 0.0,
    }, index=idx)
    result = replay_static_portfolio(
        {"A": panel}, {"A": 1.0}, {"created_utc": "2026-12-15T03:59:00"}, {}, {}, financing_annual_rate=0.0
    )
    # The 04:00 executable reference is that candle's 150 open, not the pre-gap
    # 100 close. Both the entry-hour move 150 -> 200 and 200 -> 220 are included.
    assert result["price_pnl"] == pytest.approx((200.0 - 150.0) / 150.0 + (220.0 - 200.0) / 150.0)


def test_samevenue_forward_trims_price_tail_beyond_funding_coverage():
    from scripts.replay_binance_samevenue_forward import trim_panel_to_funding_coverage

    idx = pd.date_range("2026-12-15 03:00", periods=4, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    funding = pd.DataFrame({"time": [pd.Timestamp("2026-12-15 04:00:00.053")]})
    trimmed = trim_panel_to_funding_coverage(panel, funding)
    assert list(trimmed.index) == list(idx[:2])


def test_basis_replay_models_samevenue_gross_dividend_payment():
    import pytest

    from scripts.validate_xstock_basis_carry import replay_fixed_quantity_basis_carry

    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    pair = pd.DataFrame({"close": 100.0, "close_spot": 100.0, "funding": 0.0}, index=idx)
    desired = pd.Series([0.0, 1.0, 1.0], index=idx)
    dividends = np.array([0.0, 0.0, 1.0])
    cross = replay_fixed_quantity_basis_carry(pair, desired, dividend_amounts=dividends, bar_seconds=3600.0)
    same = replay_fixed_quantity_basis_carry(
        pair, desired, dividend_amounts=dividends, perp_dividend_passthrough=True, bar_seconds=3600.0
    )
    assert cross["dividend_pnl"] == pytest.approx(0.007)
    assert same["dividend_pnl"] == pytest.approx(-0.003)


def test_static_allocation_schedule_does_not_reselect_after_first_boundary(tmp_path):
    from scripts.validate_binance_dynamic_allocation import build_allocation_schedule

    idx = pd.date_range("2026-10-01", periods=24 * 40, freq="h")
    panels = {
        "A": pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.001}, index=idx),
        "B": pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": [0.002] * (24 * 20) + [0.01] * (24 * 20)}, index=idx),
    }
    desired, rows = build_allocation_schedule(
        panels, tmp_path, pd.Timestamp("2026-10-15"), pd.Timestamp("2026-11-01"),
        top_n=1, static=True,
    )
    assert rows[0]["selected"] == ["B"]
    assert all(row["selected"] == ["B"] for row in rows)
    assert desired["A"].abs().sum() == 0.0


def test_dynamic_allocation_trailing_funding_can_be_deliberately_delayed():
    from scripts.validate_binance_dynamic_allocation import trailing_funding

    idx = pd.date_range("2026-06-01", periods=24 * 46, freq="h")
    fund = np.zeros(len(idx))
    fund[-24 * 15:] = 0.01
    panel = pd.DataFrame({"fund": fund}, index=idx)
    boundary = idx[-1] + pd.Timedelta(hours=1)
    assert trailing_funding(panel, boundary, days=14) == pytest.approx(0.01)
    assert trailing_funding(panel, boundary, days=14, lag_days=30.0) == pytest.approx(0.0)


def test_dynamic_allocation_excludes_pairs_stale_at_decision_boundary(tmp_path):
    from scripts.validate_binance_dynamic_allocation import causal_scores

    boundary = pd.Timestamp("2026-12-01")
    stale_idx = pd.date_range("2026-10-17", "2026-11-20 23:00", freq="h")
    current_idx = pd.date_range("2026-10-17", "2026-12-01 00:00", freq="h")
    panels = {
        "STALE": pd.DataFrame({"fund": 0.001}, index=stale_idx),
        "CURRENT": pd.DataFrame({"fund": 0.001}, index=current_idx),
        "GAPPED": pd.DataFrame(
            {"fund": 0.001},
            index=pd.date_range("2026-10-17", "2026-11-28 23:00", freq="h").append(
                pd.date_range("2026-12-01 01:00", "2026-12-02 00:00", freq="h")
            ),
        ),
    }
    scores = causal_scores(panels, tmp_path, boundary, funding_lag_days=30.0)
    assert list(scores.index) == ["CURRENT"]


def test_allocation_evaluation_drops_warmup_bars_from_metrics():
    from scripts.validate_binance_dynamic_allocation import evaluate_allocation

    idx = pd.date_range("2026-10-01", periods=48, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    desired = {"A": pd.Series([0.0] * 24 + [1.0] * 24, index=idx)}
    result = evaluate_allocation(
        {"A": panel}, desired, {}, evaluation_start=pd.Timestamp("2026-10-02")
    )
    assert result["bars"] == 24


def test_allocation_evaluation_reports_valid_all_cash_schedule():
    from scripts.validate_binance_dynamic_allocation import evaluate_allocation

    idx = pd.date_range("2026-10-01", periods=48, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.001}, index=idx)
    desired = {"A": pd.Series(0.0, index=idx)}
    result = evaluate_allocation(
        {"A": panel}, desired, {}, evaluation_start=pd.Timestamp("2026-10-02")
    )
    assert result["bars"] == 24
    assert result["total_return"] == 0.0
    assert result["funding_pnl"] == 0.0
    assert result["pair_count"] == 0


def test_weekly_allocation_includes_final_partial_week_rebalance(tmp_path):
    from scripts.validate_binance_dynamic_allocation import build_allocation_schedule

    idx = pd.date_range("2026-10-01", periods=24 * 62, freq="h")
    panels = {
        "A": pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.001}, index=idx),
        "B": pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.002}, index=idx),
    }
    _desired, rows = build_allocation_schedule(
        panels, tmp_path, pd.Timestamp("2026-10-15"), pd.Timestamp("2026-12-01"),
        top_n=1, static=False,
    )
    assert pd.Timestamp(rows[-1]["boundary"]) == pd.Timestamp("2026-11-26")


def test_samevenue_forward_uses_common_coverage_end_and_flags_missing_symbol():
    from scripts.replay_binance_samevenue_forward import replay_static_portfolio

    idx_a = pd.date_range("2026-12-15 03:00", periods=5, freq="h")
    idx_b = pd.date_range("2026-12-15 03:00", periods=4, freq="h")
    def panel(idx):
        return pd.DataFrame({"spot": 100.0, "perp": 100.0, "spot_open": 100.0, "perp_open": 100.0, "fund": 0.0}, index=idx)
    result = replay_static_portfolio(
        {"A": panel(idx_a), "B": panel(idx_b)}, {"A": 0.5, "B": 0.5},
        {"created_utc": "2026-12-15T03:59:00"}, {}, {}, financing_annual_rate=0.0,
    )
    assert result["end"] == "2026-12-15 06:00:00"
    missing = replay_static_portfolio(
        {"A": panel(idx_a)}, {"A": 0.5, "B": 0.5},
        {"created_utc": "2026-12-15T03:59:00"}, {}, {}, financing_annual_rate=0.0,
    )
    assert missing["error"] == "incomplete frozen-portfolio coverage"
    assert missing["missing_symbols"] == ["B"]


def test_basis_replay_charges_financing_only_while_position_open():
    import pytest

    from scripts.validate_xstock_basis_carry import replay_fixed_quantity_basis_carry

    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    pair = pd.DataFrame({"close": 100.0, "close_spot": 100.0, "funding": 0.0}, index=idx)
    desired = pd.Series([0.0, 1.0, 1.0, 0.0], index=idx)
    result = replay_fixed_quantity_basis_carry(
        pair, desired, cost_bps_per_leg=0.0, financing_annual_rate=0.365, bar_seconds=3600.0
    )
    # Charged in rows 1 and 2 while the position is open: 36.5% per year is 0.01% per 24 hours.
    assert result["financing_pnl"] == pytest.approx(-2.0 * 0.365 / 8760.0)
    assert result["total_return_on_pair_notional"] == pytest.approx(result["financing_pnl"])


def test_samevenue_forward_replay_reports_financing_drag():
    import pytest

    from scripts.replay_binance_samevenue_forward import replay_static_portfolio

    idx = pd.date_range("2026-12-15 03:00", periods=3, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "spot_open": 100.0, "perp_open": 100.0, "fund": 0.0}, index=idx)
    result = replay_static_portfolio(
        {"A": panel}, {"A": 1.0}, {"created_utc": "2026-12-15T03:59:00"}, {}, {}, roundtrip_cost_bps=0.0
    )
    assert result["financing_pnl"] == pytest.approx(-2.0 * 0.035 / 8760.0)
    assert result["total_return"] == pytest.approx(result["financing_pnl"])


def test_allocation_schedule_respects_monthly_rebalance_frequency(tmp_path):
    from scripts.validate_binance_dynamic_allocation import build_allocation_schedule

    idx = pd.date_range("2026-10-01", periods=24 * 62, freq="h")
    panels = {"A": pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.001}, index=idx)}
    _desired, rows = build_allocation_schedule(
        panels, tmp_path, pd.Timestamp("2026-10-15"), pd.Timestamp("2026-12-01"),
        top_n=1, rebalance_days=28,
    )
    assert [row["boundary"][:10] for row in rows] == ["2026-10-15", "2026-11-12"]


def test_trailing_spot_volume_uses_median_not_event_spike_mean(tmp_path):
    from scripts.validate_binance_dynamic_allocation import trailing_spot_volume

    path = tmp_path / "binance_bstock_candles"
    path.mkdir()
    start = pd.Timestamp("2026-10-01")
    rows = []
    for i in range(14 * 24):
        rows.append({
            "open_time": int((start + pd.Timedelta(hours=i)).timestamp() * 1000),
            "quote_volume": 1000.0 if i else 1_000_000.0,
        })
    pd.DataFrame(rows).to_csv(path / "abusdt_1h.csv", index=False)
    assert trailing_spot_volume(tmp_path, "A", start + pd.Timedelta(days=14)) == 1000.0


def test_financing_gated_shadow_keeps_cash_and_excludes_leveraged_symbols(tmp_path):
    from scripts.freeze_binance_samevenue_shadow import select_financing_gated_carry

    end = pd.Timestamp("2026-12-15")
    idx = pd.date_range(end - pd.Timedelta(days=7), periods=7 * 24 + 1, freq="h")
    spot_path = tmp_path / "binance_bstock_candles"
    spot_path.mkdir()
    panels = {}
    for base, fund, volume in [("AAA", 0.000008, 200_000.0), ("SOXL", 0.00002, 200_000.0), ("BBB", 0.000001, 200_000.0)]:
        panels[base] = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": fund, "fund_event": fund}, index=idx[:-1])
        pd.DataFrame({
            "open_time": [int(x.timestamp() * 1000) for x in idx],
            "quote_volume": volume,
        }).to_csv(spot_path / f"{base.lower()}busdt_1h.csv", index=False)
    weights, selected, meta = select_financing_gated_carry(
        panels, tmp_path, end,
        financing_annual_rate=0.035, roundtrip_cost_bps=28.0,
        horizon_days=90, safety_margin_annual=0.01,
    )
    assert [x["symbol"] for x in selected] == ["AAA"]
    assert weights == {"AAA": 0.25}
    assert meta["cash_weight"] == 0.75
    assert meta["required_trailing_funding_annual"] > 0.05


def test_financing_gated_shadow_can_select_cash_when_no_candidate_passes(tmp_path):
    from scripts.freeze_binance_samevenue_shadow import select_financing_gated_carry

    end = pd.Timestamp("2026-12-15")
    idx = pd.date_range(end - pd.Timedelta(days=7), periods=7 * 24 + 1, freq="h")
    spot_path = tmp_path / "binance_bstock_candles"
    spot_path.mkdir()
    pd.DataFrame({
        "open_time": [int(x.timestamp() * 1000) for x in idx],
        "quote_volume": 200_000.0,
    }).to_csv(spot_path / "aaabusdt_1h.csv", index=False)
    panels = {"AAA": pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0, "fund_event": 0.0}, index=idx[:-1])}
    weights, selected, meta = select_financing_gated_carry(panels, tmp_path, end)
    assert weights == {}
    assert selected == []
    assert meta["cash_weight"] == 1.0


def test_funding_forecast_features_are_strictly_causal():
    import pytest

    from scripts.validate_binance_funding_forecast import build_weekly_funding_features

    boundary = pd.Timestamp("2026-08-01")
    idx = pd.date_range("2026-06-01", periods=70 * 24, freq="h")
    fund = pd.Series(0.001, index=idx)
    fund[idx >= boundary] = 10.0
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": fund}, index=idx)
    vol = pd.DataFrame({"date": idx, "quote_volume": 1000.0})
    out = build_weekly_funding_features({"AAA": panel}, {"AAA": vol}, [boundary], forward_days=7)
    row = out.iloc[0]
    assert row["fund7"] == pytest.approx(0.001 * 8760.0)
    assert row["target"] == pytest.approx(10.0 * 8760.0)


def test_walkforward_funding_forecast_uses_only_earlier_weeks():
    from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS, walkforward_ridge_forecast

    rows = []
    for week in range(8):
        boundary = pd.Timestamp("2026-07-01") + pd.Timedelta(days=7 * week)
        for n in range(15):
            signal = (n + week) % 3
            row = {col: 0.0 for col in FEATURE_COLUMNS}
            row.update({
                "boundary": boundary,
                "symbol": f"S{n}",
                "target": 0.01 * signal,
                "fund7": 0.01 * signal,
                "fund14": 0.01 * signal,
                "fund28": 0.01 * signal,
                "fundpos14": 1.0,
                "vol7": 0.1,
                "vol14": 0.1,
                "medvol14": 1.0,
                "age": 100.0,
            })
            rows.append(row)
    weekly, summary = walkforward_ridge_forecast(pd.DataFrame(rows), min_train_weeks=6)
    assert list(weekly["boundary"]) == [str(pd.Timestamp("2026-08-12").isoformat()), str(pd.Timestamp("2026-08-19").isoformat())]
    assert summary["weeks"] == 2


def test_dynamic_allocation_panel_loading_does_not_use_future_row_count(tmp_path):
    from scripts.validate_binance_dynamic_allocation import load_full_history_panels

    idx = pd.date_range("2026-11-20", periods=30, freq="h")
    spot_dir = tmp_path / "binance_bstock_candles"
    futures_dir = tmp_path / "binance_equity_futures"
    spot_dir.mkdir()
    futures_dir.mkdir()
    pd.DataFrame({
        "date": idx,
        "open": 100.0,
        "close": 100.0,
    }).to_csv(spot_dir / "abusdt_1h.csv", index=False)
    pd.DataFrame({
        "open_time": [int(x.timestamp() * 1000) for x in idx],
        "open": 100.0,
        "close": 100.0,
    }).to_csv(futures_dir / "ausdt_1h.csv", index=False)
    pd.DataFrame({
        "calc_time": [int(x.timestamp() * 1000) for x in idx[::8]],
        "last_funding_rate": 0.0,
    }).to_csv(futures_dir / "ausdt_funding.csv", index=False)
    panels = load_full_history_panels(tmp_path, ["A"], pd.Timestamp("2026-06-01"), pd.Timestamp("2026-12-01"))
    assert list(panels) == ["A"]


def test_forward_replay_never_enters_before_frozen_decision_boundary():
    from scripts.replay_binance_samevenue_forward import first_executable_boundary

    idx = pd.date_range("2026-12-15 04:00", periods=5, freq="h")
    decision = {"created_utc": "2026-12-15T04:49:00+00:00", "decision_boundary": "2026-12-15T06:00:00"}
    assert first_executable_boundary(idx, decision) == pd.Timestamp("2026-12-15 06:00")
    decision["decision_boundary"] = "2026-12-15T04:00:00"
    assert first_executable_boundary(idx, decision) == pd.Timestamp("2026-12-15 05:00")


def test_freeze_shadow_rejects_partial_trailing_funding_windows():
    from scripts.freeze_binance_samevenue_shadow import trailing_funding_annualized

    end = pd.Timestamp("2026-12-15")
    idx = pd.date_range(end - pd.Timedelta(days=2), periods=2 * 24, freq="h")
    panel = pd.DataFrame({"fund": 0.001}, index=idx)
    funding, events = trailing_funding_annualized(panel, end, days=7)
    assert not np.isfinite(funding)
    assert events == 0


def test_freeze_shadow_liquidity_excludes_cutoff_straddling_candle(tmp_path):
    from scripts.freeze_binance_samevenue_shadow import robust_median_spot_volume

    path = tmp_path / "binance_bstock_candles"
    path.mkdir()
    start = pd.Timestamp("2026-12-01")
    rows = []
    for i in range(14 * 24):
        ts = start + pd.Timedelta(hours=i)
        rows.append({"open_time": int(ts.timestamp() * 1000), "quote_volume": 1000.0})
    rows.append({"open_time": int((start + pd.Timedelta(days=14)).timestamp() * 1000), "quote_volume": 1_000_000.0})
    pd.DataFrame(rows).to_csv(path / "abusdt_1h.csv", index=False)
    end = start + pd.Timedelta(days=14, minutes=30)
    assert robust_median_spot_volume(tmp_path, "A", end) == 1000.0


def test_freeze_shadow_normalizes_timezone_aware_cli_timestamps():
    from scripts.freeze_binance_samevenue_shadow import as_naive_utc

    assert as_naive_utc("2026-12-15T06:00:00Z") == pd.Timestamp("2026-12-15 06:00")
    assert as_naive_utc("2026-12-15T09:30:00+03:30") == pd.Timestamp("2026-12-15 06:00")


def test_funding_forecast_shadow_uses_model_gate_and_cash(tmp_path):
    from scripts.freeze_binance_funding_forecast_shadow import select_forecast_gated_carry
    from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS

    rows = []
    for week in range(10):
        boundary = pd.Timestamp("2026-07-01") + pd.Timedelta(days=7 * week)
        for n, level in enumerate([0.02, 0.04, 0.08, 0.12]):
            row = {col: 0.0 for col in FEATURE_COLUMNS}
            row.update({"boundary": boundary, "symbol": f"T{n}", "fund7": level, "fund14": level, "fund28": level, "target": level})
            rows.append(row)
    train = pd.DataFrame(rows)
    current_rows = []
    for symbol, level in [("AAA", 0.12), ("BBB", 0.01), ("SOXL", 0.20)]:
        row = {col: 0.0 for col in FEATURE_COLUMNS}
        row.update({"boundary": pd.Timestamp("2026-12-15"), "symbol": symbol, "fund7": level, "fund14": level, "fund28": level, "target": np.nan})
        current_rows.append(row)
    current = pd.DataFrame(current_rows)
    spot_path = tmp_path / "binance_bstock_candles"
    spot_path.mkdir()
    idx = pd.date_range("2026-12-01", periods=14 * 24, freq="h")
    for symbol in ["AAA", "BBB", "SOXL"]:
        pd.DataFrame({
            "open_time": [int(x.timestamp() * 1000) for x in idx],
            "quote_volume": 200_000.0,
        }).to_csv(spot_path / f"{symbol.lower()}busdt_1h.csv", index=False)
    weights, selected, meta = select_forecast_gated_carry(train, current, tmp_path, pd.Timestamp("2026-12-15"))
    assert [x["symbol"] for x in selected] == ["AAA"]
    assert weights == {"AAA": 0.25}
    assert meta["cash_weight"] == 0.75
    assert all(x["symbol"] != "SOXL" for x in selected)


def test_funding_forecast_loader_preserves_price_tail_for_causal_price_features(tmp_path):
    from scripts.validate_binance_funding_forecast import load_panels

    idx = pd.date_range("2026-11-25", periods=150, freq="h")
    spot_dir = tmp_path / "binance_bstock_candles"
    futures_dir = tmp_path / "binance_equity_futures"
    spot_dir.mkdir()
    futures_dir.mkdir()
    pd.DataFrame({
        "date": idx,
        "open": 100.0,
        "close": 100.0,
    }).to_csv(spot_dir / "abusdt_1h.csv", index=False)
    pd.DataFrame({
        "open_time": [int(x.timestamp() * 1000) for x in idx],
        "open": 100.0,
        "close": 100.0,
    }).to_csv(futures_dir / "ausdt_1h.csv", index=False)
    pd.DataFrame({
        "calc_time": [int(x.timestamp() * 1000) for x in idx[:110]],
        "last_funding_rate": [0.0] * 110,
    }).to_csv(futures_dir / "ausdt_funding.csv", index=False)
    panels = load_panels(tmp_path, ["A"], pd.Timestamp("2026-06-01"), idx[-1] + pd.Timedelta(hours=1))
    assert len(panels["A"]) == 150
    assert panels["A"].index.max() == idx[-1]


def test_funding_forecast_intrahour_boundary_skips_straddling_candle():
    from scripts.validate_binance_funding_forecast import build_weekly_funding_features

    boundary = pd.Timestamp("2026-08-01 00:30")
    idx = pd.date_range("2026-06-01", periods=70 * 24, freq="h")
    fund = pd.Series(0.0, index=idx)
    fund[idx == pd.Timestamp("2026-08-01 00:00")] = 100.0
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": fund}, index=idx)
    vol = pd.DataFrame({"date": idx, "quote_volume": 1000.0})
    out = build_weekly_funding_features({"AAA": panel}, {"AAA": vol}, [boundary], forward_days=7)
    assert out.iloc[0]["fund7"] == 0.0
    assert out.iloc[0]["target"] == 0.0


def test_funding_forecast_keeps_causal_rows_with_missing_outcomes():
    from scripts.validate_binance_funding_forecast import build_weekly_funding_features

    boundary = pd.Timestamp("2026-07-01")
    idx = pd.date_range("2026-06-01", periods=40 * 24, freq="h")
    full = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    short = full.loc[:boundary - pd.Timedelta(hours=1)].copy()
    vol = pd.DataFrame({"date": idx, "quote_volume": 1000.0})
    out = build_weekly_funding_features(
        {"AAA": full, "BBB": short},
        {"AAA": vol, "BBB": vol},
        [boundary],
        forward_days=7,
    )
    rows = {row["symbol"]: row for row in out.to_dict("records")}
    assert "BBB" in rows
    assert not np.isfinite(rows["BBB"]["target"])


def test_walkforward_funding_forecast_handles_empty_and_constant_scores():
    from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS, walkforward_ridge_forecast

    weekly, summary = walkforward_ridge_forecast(pd.DataFrame())
    assert weekly.empty and summary == {}
    rows = []
    for week in range(8):
        boundary = pd.Timestamp("2026-07-01") + pd.Timedelta(days=7 * week)
        for n in range(15):
            row = {col: 0.0 for col in FEATURE_COLUMNS}
            row.update({"boundary": boundary, "symbol": f"S{n}", "target": 0.0})
            rows.append(row)
    weekly, summary = walkforward_ridge_forecast(pd.DataFrame(rows), min_train_weeks=6)
    assert len(weekly) == 2
    assert weekly["rank_ic_model"].isna().all()


def test_forecast_json_safety_converts_nonfinite_values():
    import json

    from scripts.validate_binance_funding_forecast import json_safe

    encoded = json_safe({"a": float("nan"), "b": [float("inf"), 1.0]})
    json.dumps(encoded, allow_nan=False)
    assert encoded == {"a": None, "b": [None, 1.0]}


def test_freeze_shadow_rejects_stale_funding_coverage_as_missing_not_zero():
    from scripts.freeze_binance_samevenue_shadow import trailing_funding_annualized

    end = pd.Timestamp("2026-12-15")
    idx = pd.date_range(end - pd.Timedelta(days=10), periods=10 * 24, freq="h")
    fund_event = pd.Series(np.nan, index=idx)
    events = pd.date_range(idx[0], periods=21, freq="8h")
    fund_event.loc[events] = 0.001
    panel = pd.DataFrame({"fund": 0.0, "fund_event": fund_event}, index=idx)
    panel.loc[events, "fund"] = 0.001
    funding, event_count = trailing_funding_annualized(panel, end, days=7)
    assert not np.isfinite(funding)
    assert event_count == 0


def test_funding_forecast_preserves_observed_partial_week_funding():
    from scripts.validate_binance_funding_forecast import build_weekly_funding_features

    boundary = pd.Timestamp("2026-07-01")
    idx = pd.date_range("2026-06-01", periods=35 * 24, freq="h")
    fund = pd.Series(0.0, index=idx)
    fund[idx == boundary] = 1.0
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": fund}, index=idx)
    short = panel.loc[:boundary + pd.Timedelta(hours=23)].copy()
    vol = pd.DataFrame({"date": idx, "quote_volume": 1000.0})
    out = build_weekly_funding_features({"AAA": short}, {"AAA": vol}, [boundary], forward_days=7)
    row = out.iloc[0]
    assert row["target"] == pytest.approx((1.0 / (7.0 * 24.0)) * 8760.0)
    assert row["target_coverage"] == pytest.approx(1.0 / 7.0)


def test_funding_forecast_shadow_records_cash_when_current_universe_empty(tmp_path):
    from scripts.freeze_binance_funding_forecast_shadow import select_forecast_gated_carry
    from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS

    rows = []
    for week in range(8):
        boundary = pd.Timestamp("2026-07-01") + pd.Timedelta(days=7 * week)
        for level in [0.02, 0.08]:
            row = {col: 0.0 for col in FEATURE_COLUMNS}
            row.update({"boundary": boundary, "symbol": "T", "fund7": level, "fund14": level, "fund28": level, "target": level})
            rows.append(row)
    current = pd.DataFrame(columns=["boundary", "symbol", "target"] + FEATURE_COLUMNS)
    weights, selected, meta = select_forecast_gated_carry(pd.DataFrame(rows), current, tmp_path, pd.Timestamp("2026-12-15"))
    assert weights == {}
    assert selected == []
    assert meta["cash_weight"] == 1.0


def test_forward_replay_summarizes_parallel_experiments_independently():
    from scripts.replay_binance_samevenue_forward import summarize_latest_experiments

    decisions = [
        {"experiment": "a", "decision_boundary": "06", "created_utc": "05"},
        {"experiment": "b", "decision_boundary": "06", "created_utc": "05:01"},
    ]
    replays = [
        {"decision_boundary": "06", "decision_created_utc": "05", "portfolios": {"pa": {"total_return": 1}}},
        {"decision_boundary": "06", "decision_created_utc": "05:01", "portfolios": {"pb": {"total_return": 2}}},
    ]
    out = summarize_latest_experiments(decisions, replays)
    assert out["a"]["portfolios"] == {"pa": {"total_return": 1}}
    assert out["b"]["portfolios"] == {"pb": {"total_return": 2}}


def test_funding_forecast_rejects_stale_event_coverage_without_using_future():
    from scripts.validate_binance_funding_forecast import build_weekly_funding_features

    boundary = pd.Timestamp("2026-12-15")
    idx = pd.date_range("2026-11-01", periods=44 * 24, freq="h")
    events = pd.date_range(idx[0], periods=120, freq="8h")
    fund_event = pd.Series(np.nan, index=idx)
    fund_event.loc[events] = 0.0
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0, "fund_event": fund_event}, index=idx)
    vol = pd.DataFrame({"date": idx, "quote_volume": 1000.0})
    out = build_weekly_funding_features({"AAA": panel}, {"AAA": vol}, [boundary], forward_days=1)
    assert out.empty
    complete_event = pd.Series(np.nan, index=idx)
    complete_events = pd.date_range(idx[0], boundary - pd.Timedelta(hours=8), freq="8h")
    complete_event.loc[complete_events] = 0.0
    panel["fund_event"] = complete_event
    out = build_weekly_funding_features({"AAA": panel}, {"AAA": vol}, [boundary], forward_days=1)
    assert not out.empty


def test_frozen_forecast_training_matches_validated_coverage_rule():
    from scripts.freeze_binance_funding_forecast_shadow import train_funding_forecast_model
    from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS

    rows = []
    for coverage in [1.0, 0.2]:
        row = {col: 0.0 for col in FEATURE_COLUMNS}
        row.update({"boundary": pd.Timestamp("2026-07-01"), "symbol": "A", "target": 0.1, "target_coverage": coverage})
        rows.append(row)
    _, train = train_funding_forecast_model(pd.DataFrame(rows))
    assert len(train) == 1
    assert train.iloc[0]["target_coverage"] == 1.0


def test_monthly_premium_downloader_normalizes_base_symbols():
    from scripts.download_binance_premium_monthly import normalize_usdt_symbol

    assert normalize_usdt_symbol("nvda") == "NVDAUSDT"
    assert normalize_usdt_symbol("NVDAUSDT") == "NVDAUSDT"


def test_premium_mechanism_features_are_causal():
    from scripts.validate_binance_funding_forecast import premium_feature_values

    end = pd.Timestamp("2026-07-01")
    idx = pd.date_range("2026-06-01", periods=40 * 24, freq="h")
    close = pd.Series(0.001, index=idx)
    close[idx >= end] = 10.0
    premium = pd.DataFrame({"date": idx, "close": close, "count": 720})
    out = premium_feature_values(premium, end)
    assert out["prem14"] == pytest.approx(0.001 * 1095.0)
    assert out["premend"] == pytest.approx(0.001 * 1095.0)
    assert out["premavail"] == pytest.approx(1.0)


def test_funding_forecast_target_coverage_counts_settlements_not_price_candles():
    from scripts.validate_binance_funding_forecast import build_weekly_funding_features

    boundary = pd.Timestamp("2026-12-01")
    idx = pd.date_range("2026-11-01", periods=40 * 24, freq="h")
    past_events = pd.date_range(idx[0], boundary - pd.Timedelta(hours=8), freq="8h")
    fund_event = pd.Series(np.nan, index=idx)
    fund_event.loc[past_events] = 0.0
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0, "fund_event": fund_event}, index=idx)
    vol = pd.DataFrame({"date": idx, "quote_volume": 1000.0})
    premium = pd.DataFrame({"date": idx, "close": 0.0, "count": 720})
    out = build_weekly_funding_features({"AAA": panel}, {"AAA": vol}, [boundary], {"AAA": premium}, forward_days=7)
    row = out.iloc[0]
    assert not np.isfinite(row["target"])
    assert row["target_coverage"] == 0.0


def test_minute_premium_aggregation_uses_last_close_and_sample_count():
    from scripts.validate_binance_funding_forecast import aggregate_minute_premium_to_hourly

    idx = pd.date_range("2026-12-01 00:00", periods=3, freq="min")
    minute = pd.DataFrame({"date": idx[[1, 2, 0]], "close": [2.0, 3.0, 1.0], "count": [12, 12, 12]})
    out = aggregate_minute_premium_to_hourly(minute)
    assert len(out) == 1
    assert out.iloc[0]["close"] == 3.0
    assert out.iloc[0]["count"] == 36


def test_premium_mechanism_features_reject_stale_archives():
    from scripts.validate_binance_funding_forecast import premium_feature_values

    end = pd.Timestamp("2026-07-01")
    idx = pd.date_range("2026-06-01", periods=20 * 24, freq="h")
    premium = pd.DataFrame({"date": idx, "close": 0.001, "count": 720})
    out = premium_feature_values(premium, end)
    assert not np.isfinite(out["premend"])
    assert not np.isfinite(out["premw8"])


def test_premium_features_apply_tradfi_offhours_coefficient_causally():
    from scripts.validate_binance_funding_forecast import premium_feature_values

    dates = pd.date_range("2026-12-05", periods=48, freq="h")
    premium = pd.DataFrame({"date": dates, "close": 0.001, "count": 720})
    out = premium_feature_values(premium, pd.Timestamp("2026-12-07"))
    assert out["prem7"] == pytest.approx(1.095)
    assert out["premadj7"] == pytest.approx(1.095 * (47.0 / 96.0 + 1.0 / 48.0))
    assert out["premofffrac7"] == pytest.approx(47.0 / 48.0)

    before = premium_feature_values(premium.assign(date=dates - pd.Timedelta(days=190)), pd.Timestamp("2026-05-29"))
    assert before["premadj7"] == pytest.approx(before["prem7"])
    assert before["premofffrac7"] == pytest.approx(0.0)


def test_ml_allocation_keeps_fixed_position_weight_when_count_changes(monkeypatch):
    from pathlib import Path

    import scripts.validate_binance_ml_carry_allocation as ml_allocation

    class StaticModel:
        def predict(self, frame):
            return frame["fund7"].to_numpy(dtype=float)

    monkeypatch.setattr(ml_allocation, "fit_ridge", lambda train, columns: (StaticModel(), len(train)))
    monkeypatch.setattr(ml_allocation, "robust_median_spot_volume", lambda root, base, end: 1_000_000.0)
    boundaries = list(pd.date_range("2026-07-01", periods=8, freq="7D"))
    rows = []
    for bi, boundary in enumerate(boundaries):
        for symbol, score in [("AAA", 0.10), ("BBB", -0.05 if bi == 6 else 0.04)]:
            rows.append({"boundary": boundary, "symbol": symbol, "fund7": score, "target": score, "target_coverage": 1.0})
    features = pd.DataFrame(rows)
    idx = pd.date_range("2026-07-01", periods=70 * 24, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    desired, schedule = ml_allocation.build_ml_allocation_schedule(
        features, {"AAA": panel, "BBB": panel.copy()}, Path("unused"),
        feature_columns=["fund7"], top_n=2, buffer=1, require_positive_net=True,
        financing_annual_rate=0.0, safety_margin_annual=0.0,
    )
    first = pd.Timestamp(schedule[0]["boundary"])
    second = pd.Timestamp(schedule[1]["boundary"])
    aaa = desired["AAA"]
    first_weight = float(aaa[(aaa.index > first) & (aaa.index < second)].iloc[0])
    second_weight = float(aaa[aaa.index > second].iloc[0])
    assert first_weight == pytest.approx(0.5)
    assert second_weight == pytest.approx(0.5)
    assert schedule[0]["selected"] == ["AAA"]
    assert set(schedule[1]["selected"]) == {"AAA", "BBB"}


def test_regime_validation_causal_training_and_zero_fills_missing_top5(monkeypatch, tmp_path):
    import scripts.validate_binance_funding_regime_shift as regime
    from scripts.validate_binance_funding_forecast import FEATURE_COLUMNS

    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    universe = tmp_path / "universe.json"
    universe.write_text(json.dumps({"overlap_symbols": symbols}))
    monkeypatch.setattr(regime, "load_panels", lambda root, syms, start, end: {x: object() for x in syms})
    monkeypatch.setattr(regime, "spot_volume_frame", lambda root, base: (_ for _ in ()).throw(RuntimeError("unused")))
    monkeypatch.setattr(regime, "monthly_premium_frame", lambda root, base: (_ for _ in ()).throw(RuntimeError("unused")))
    monkeypatch.setattr(regime, "robust_median_spot_volume", lambda root, base, boundary: 1_000_000.0)

    eval_boundary = pd.Timestamp("2026-12-03")

    def fake_build(panels, volume_frames, boundaries, premium_frames, include_target=True):
        rows = []
        for boundary in boundaries:
            for i, symbol in enumerate(symbols):
                rows.append({
                    "boundary": pd.Timestamp(boundary), "symbol": symbol,
                    "target": np.nan if pd.Timestamp(boundary) == eval_boundary and i == 0 else 0.01,
                    "target_coverage": 1.0, "fund7": 0.01, "fund14": 0.01,
                    **{column: 0.0 for column in FEATURE_COLUMNS},
                })
        return pd.DataFrame(rows)

    captured = []

    class StaticModel:
        def predict(self, frame):
            return frame["fund7"].to_numpy(dtype=float)

    def fake_train(features):
        captured.append(features.copy())
        return StaticModel(), features

    monkeypatch.setattr(regime, "build_weekly_funding_features", fake_build)
    monkeypatch.setattr(regime, "train_funding_forecast_model", fake_train)
    out = regime.evaluate_forecast_boundaries(
        tmp_path, universe, pd.Timestamp("2026-12-15"), [eval_boundary], train_end=pd.Timestamp("2026-12-15")
    )
    assert len(captured) == 1
    assert bool((captured[0]["boundary"] + pd.Timedelta(days=7) <= eval_boundary).all())
    assert pd.Timestamp("2026-12-02") not in set(captured[0]["boundary"])
    all_rows = [row for row in out["results"] if row["universe"] == "all" and row["model"] == "mechanism_ridge"]
    assert all_rows[0]["top5_future_funding"] == pytest.approx(0.008)


def test_ml_allocation_grid_includes_final_weekly_rebalance():
    from scripts.validate_binance_ml_carry_allocation import allocation_boundaries

    boundaries = allocation_boundaries(pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-01"))
    assert boundaries[-2:] == [pd.Timestamp("2026-11-18"), pd.Timestamp("2026-11-25")]


def test_ml_allocation_hysteresis_holds_between_entry_and_exit_thresholds(monkeypatch):
    from pathlib import Path

    import scripts.validate_binance_ml_carry_allocation as ml_allocation

    class StaticModel:
        def predict(self, frame):
            return frame["fund7"].to_numpy(dtype=float)

    monkeypatch.setattr(ml_allocation, "fit_ridge", lambda train, columns: (StaticModel(), len(train)))
    monkeypatch.setattr(ml_allocation, "robust_median_spot_volume", lambda root, base, end: 1_000_000.0)
    boundaries = list(pd.date_range("2026-07-01", periods=9, freq="7D"))
    rows = []
    for bi, boundary in enumerate(boundaries):
        aaa_score = 0.10 if bi < 7 else (0.04 if bi == 7 else 0.02)
        rows.append({"boundary": boundary, "symbol": "AAA", "fund7": aaa_score, "target": aaa_score, "target_coverage": 1.0})
        rows.append({"boundary": boundary, "symbol": "BBB", "fund7": 0.0, "target": 0.0, "target_coverage": 1.0})
    features = pd.DataFrame(rows)
    idx = pd.date_range("2026-07-01", periods=80 * 24, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    _, schedule = ml_allocation.build_ml_allocation_schedule(
        features, {"AAA": panel, "BBB": panel.copy()}, Path("unused"),
        feature_columns=["fund7"], top_n=2, hysteresis=True,
    )
    assert schedule[0]["selected"] == ["AAA"]
    assert schedule[1]["selected"] == ["AAA"]
    assert schedule[2]["selected"] == []


def test_entry_book_impact_uses_first_causal_activation_snapshot():
    from scripts.binance_hl_carry_paper import entry_book_impact_bps

    rows = [
        {
            "decision_boundary": "2026-12-15T00:00:00", "ts": "2026-12-15T00:05:00+00:00",
            "weights": {"NVDA": 0.0},
            "liquidity": {"NVDA": {"spot_buy_cost_bps": 9.0, "perp_sell_cost_bps": 8.0, "spot_complete": True, "perp_complete": True}},
        },
        {
            "decision_boundary": "2026-12-15T01:00:00", "ts": "2026-12-15T01:05:00+00:00",
            "weights": {"NVDA": 0.125},
            "liquidity": {"NVDA": {"spot_buy_cost_bps": 2.0, "perp_sell_cost_bps": 1.0, "spot_complete": True, "perp_complete": True}},
        },
    ]
    assert entry_book_impact_bps(rows, "NVDA") == (2.0, 1.0)
    assert entry_book_impact_bps(rows, "NVDA", "liquidity_shadow") == (0.0, 0.0)


def test_entry_book_impact_rejects_partial_visible_book():
    from scripts.binance_hl_carry_paper import entry_book_impact_bps

    rows = [{
        "decision_boundary": "2026-12-15T01:00:00", "ts": "2026-12-15T01:05:00+00:00",
        "weights": {"NVDA": 0.125},
        "liquidity": {"NVDA": {
            "spot_buy_cost_bps": 2.0, "perp_sell_cost_bps": 1.0,
            "spot_complete": False, "perp_complete": True,
        }},
    }]
    assert entry_book_impact_bps(rows, "NVDA") is None


def test_binance_hl_margin_risk_reports_liquidation_buffer(tmp_path):
    import scripts.validate_binance_hl_margin_risk as margin_risk

    cache = tmp_path / "cache"
    (cache / "binance").mkdir(parents=True)
    (cache / "hl_candles").mkdir()
    idx = pd.date_range("2026-12-01", periods=36, freq="h")
    spot = pd.DataFrame({
        "open_time": (idx.astype(int) // 10**6).astype(int),
        "close": 100.0,
    })
    spot.to_csv(cache / "binance" / "nvda_binance_1h.csv", index=False)
    perp_close = np.linspace(100.0, 101.0, len(idx))
    perp = pd.DataFrame({
        "t": (idx.astype(int) // 10**6).astype(int),
        "c": perp_close,
    })
    perp.to_csv(cache / "hl_candles" / "xyz_nvda_1h.csv", index=False)
    decisions = [{
        "decision_boundary": "2026-12-15T00:00:00",
        "weights": {"NVDA": 1.0},
        "funding_forecasts": {"NVDA": {"max_leverage": 10, "only_isolated": False}},
    }]
    rows = margin_risk.margin_risk_rows(decisions, cache)
    assert rows[0]["symbol"] == "NVDA"
    assert rows[0]["initial_margin_rate"] == pytest.approx(0.1)
    assert rows[0]["estimated_maintenance_margin_rate"] == pytest.approx(0.05)
    assert rows[0]["max_adverse_basis_move_24h"] > 0.0
    assert "5" in rows[0]["leverage_scenarios"]


def test_entry_margin_fraction_uses_first_causal_activation_leverage():
    from scripts.binance_hl_carry_paper import entry_margin_fraction

    rows = [
        {
            "decision_boundary": "2026-12-15T00:00:00", "ts": "2026-12-15T00:05:00+00:00",
            "weights": {"NVDA": 0.0},
            "net_capacity_shadow": {"weights": {"NVDA": 0.0}},
            "funding_forecasts": {"NVDA": {"max_leverage": 20}},
        },
        {
            "decision_boundary": "2026-12-15T01:00:00", "ts": "2026-12-15T01:05:00+00:00",
            "weights": {"NVDA": 0.125},
            "net_capacity_shadow": {
                "weights": {"NVDA": 0.125},
                "scores": {"NVDA": {"assumed_leverage": 4.0}},
            },
            "funding_forecasts": {"NVDA": {"max_leverage": 10}},
        },
    ]
    assert entry_margin_fraction(rows, "NVDA") == pytest.approx(0.1)
    assert entry_margin_fraction(rows, "NVDA", "net_capacity_shadow") == pytest.approx(0.25)
    assert entry_margin_fraction(rows, "NVDA", "liquidity_shadow") == pytest.approx(0.0)


def test_net_capacity_shadow_ranks_financing_and_impact_adjusted_carry():
    from scripts.binance_hl_carry_paper import select_net_capacity_shadow_targets

    trailing = {"A": 0.000012, "B": 0.000012, "C": 0.000002}
    liquidity = {
        "A": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 1.0},
        "B": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 20.0},
        "C": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 1.0},
    }
    forecasts = {
        key: {"metadata_available": True, "max_leverage": 10, "only_isolated": False}
        for key in trailing
    }
    weights, scores = select_net_capacity_shadow_targets(trailing, liquidity, forecasts, 2)
    assert weights == {"A": 0.5, "B": 0.5}
    assert scores["A"]["net_carry_annual"] > scores["B"]["net_carry_annual"]
    assert scores["A"]["assumed_leverage"] == 5.0
    assert scores["B"]["amortized_roundtrip_cost_annual"] > scores["A"]["amortized_roundtrip_cost_annual"]
    assert "C" not in weights


def test_net_capacity_shadow_rejects_negative_net_carry_candidates():
    from scripts.binance_hl_carry_paper import select_net_capacity_shadow_targets

    trailing = {"A": 0.000002}
    liquidity = {"A": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 1.0}}
    forecasts = {"A": {"metadata_available": True, "max_leverage": 10, "only_isolated": False}}
    weights, scores = select_net_capacity_shadow_targets(trailing, liquidity, forecasts, 2)
    assert weights == {}
    assert scores["A"]["net_carry_annual"] < 0.0


def test_elapsed_basis_changes_requires_exact_elapsed_hours():
    import scripts.validate_binance_hl_margin_risk as margin_risk

    idx = pd.to_datetime(["2026-12-01 00:00", "2026-12-01 01:00", "2026-12-01 03:00", "2026-12-02 00:00"])
    basis = pd.Series([0.0, 0.1, 0.3, 0.2], index=idx)
    assert margin_risk.elapsed_basis_changes(basis, 1).tolist() == [0.1]
    assert margin_risk.elapsed_basis_changes(basis, 24).tolist() == [0.2]


def test_margin_risk_rejects_missing_leverage_metadata(tmp_path):
    import scripts.validate_binance_hl_margin_risk as margin_risk

    decisions = [{
        "decision_boundary": "2026-12-15T00:00:00",
        "weights": {"NVDA": 1.0},
        "funding_forecasts": {"NVDA": {"only_isolated": False}},
    }]
    rows = margin_risk.margin_risk_rows(decisions, tmp_path)
    assert rows[0]["error"] == "missing leverage metadata"
    assert "isolated_liquidation_buffer_fraction" not in rows[0]


def test_worst_margin_risk_ratio_ignores_missing_values():
    import scripts.validate_binance_hl_margin_risk as margin_risk

    assert margin_risk.worst_risk_ratio([{}, {"historical_max_24h_over_isolated_buffer": None}]) is None
    assert margin_risk.worst_risk_ratio([
        {"historical_max_24h_over_isolated_buffer": float("nan")},
        {"historical_max_24h_over_isolated_buffer": 0.4},
    ]) == pytest.approx(0.4)


def test_liquidity_shadow_respects_explicit_candidate_universe():
    from scripts.binance_hl_carry_paper import select_liquidity_margin_shadow_targets

    trailing = {"A": 0.00001, "B": 0.00002}
    liquidity = {
        key: {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 1.0}
        for key in trailing
    }
    forecasts = {
        key: {"metadata_available": True, "max_leverage": 10, "only_isolated": False}
        for key in trailing
    }
    assert select_liquidity_margin_shadow_targets(
        trailing, liquidity, forecasts, 2, candidates={"A"}
    ) == {"A": 0.5}


def test_shadow_portfolio_recorded_only_after_definition_exists():
    from scripts.binance_hl_carry_paper import portfolio_recorded

    before = {"weights": {"NVDA": 0.125}}
    after = {"weights": {"NVDA": 0.125}, "net_capacity_shadow": {"weights": {}}}
    assert not portfolio_recorded(before, "net_capacity_shadow")
    assert portfolio_recorded(after, "net_capacity_shadow")
    assert portfolio_recorded(before, "primary")


def test_isolated_short_margin_simulation_triggers_on_adverse_price_move():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 110.0, 125.0],
        "funding_rate": 0.0,
        "funding_observed": 1,
    }, index=idx)
    result = simulate_isolated_short_margin(panel, leverage=5.0, max_leverage=10.0)
    assert result["liquidated"] is True
    assert result["liquidation_time"] <= idx[-1]
    assert result["min_margin_ratio"] <= 1.0


def test_isolated_short_margin_simulation_credits_positive_funding():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    base = pd.DataFrame({
        "close": [100.0, 112.0, 112.0],
        "funding_rate": 0.0,
        "funding_observed": 1,
    }, index=idx)
    funded = base.copy()
    funded.loc[idx[1], "funding_rate"] = 0.02
    plain = simulate_isolated_short_margin(base, leverage=5.0, max_leverage=10.0)
    rescued = simulate_isolated_short_margin(funded, leverage=5.0, max_leverage=10.0)
    assert rescued["funding_cash_per_notional"] == pytest.approx(0.02 * 1.12)
    assert rescued["equity_end_per_notional"] > plain["equity_end_per_notional"]
    assert rescued["min_margin_ratio"] > plain["min_margin_ratio"]


def test_isolated_short_margin_missing_funding_censors_unknown_verdict():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 101.0, 102.0],
        "funding_rate": 0.0,
        "funding_observed": [1, 0, 1],
    }, index=idx)
    result = simulate_isolated_short_margin(panel, leverage=5.0, max_leverage=10.0)
    assert result["coverage_censored"] is True
    assert result["liquidated"] is None
    assert result["bars"] == 1


def test_isolated_short_margin_stops_accruing_after_liquidation():
    from scripts.validate_binance_hl_margin_risk import simulate_isolated_short_margin

    idx = pd.date_range("2026-01-01 01:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "close": [100.0, 113.0, 125.0, 90.0],
        "funding_rate": [0.0, 0.0, 0.0, 1.0],
        "funding_observed": 1,
    }, index=idx)
    result = simulate_isolated_short_margin(panel, leverage=5.0, max_leverage=10.0)
    assert result["liquidated"] is True
    assert result["end_time"] == result["liquidation_time"]
    assert result["funding_cash_per_notional"] == pytest.approx(0.0)
    assert result["equity_end_per_notional"] < 0.0


def test_liquidation_summary_keeps_pre_censor_margin_low():
    from scripts.validate_binance_hl_margin_risk import liquidation_summary

    rows = [{"symbol": "NVDA", "liquidation_simulations": {"5": {
        "liquidated": None, "min_margin_ratio": 1.25,
    }}}]
    summary = liquidation_summary(rows)
    assert summary["5"]["min_margin_ratio"] == pytest.approx(1.25)
    assert summary["5"]["censored_symbols"] == ["NVDA"]
    assert summary["5"]["liquidated_count"] == 0


def test_margin_hardened_shadow_keeps_transient_missing_inputs():
    from scripts.binance_hl_carry_paper import select_margin_hardened_shadow_targets

    targets, diag = select_margin_hardened_shadow_targets(
        {"NVDA": float("nan")}, {},
        {"NVDA": {"metadata_available": True}},
        {"NVDA": 0.125}, {"NVDA": 0}, 8,
    )
    assert targets["NVDA"] == pytest.approx(0.125)
    assert diag["missing_input_symbols"] == ["NVDA"]
    assert diag["kept_with_incomplete_current_score"] == ["NVDA"]


def test_margin_hardened_shadow_exits_persistent_missing_inputs():
    from scripts.binance_hl_carry_paper import select_margin_hardened_shadow_targets

    targets, diag = select_margin_hardened_shadow_targets(
        {"NVDA": float("nan")}, {},
        {"NVDA": {"metadata_available": True}},
        {"NVDA": 0.125}, {"NVDA": 6}, 8,
        max_missing_data_rows=6,
    )
    assert targets == {}
    assert diag["exited"]["NVDA"] == "persistent_missing_inputs"


def test_margin_hardened_shadow_hysteresis_and_positive_entry():
    from scripts.binance_hl_carry_paper import select_margin_hardened_shadow_targets

    scores = {
        "NVDA": {"net_carry_annual": -0.005},
        "MU": {"net_carry_annual": 0.02},
    }
    targets, diag = select_margin_hardened_shadow_targets(
        {"NVDA": 1e-6, "MU": 2e-6}, scores,
        {"NVDA": {"metadata_available": True}, "MU": {"metadata_available": True}},
        {"NVDA": 0.125}, {"NVDA": 0, "MU": 0}, 8,
    )
    assert targets["NVDA"] == pytest.approx(0.125)
    assert targets["MU"] == pytest.approx(0.125)
    scores["NVDA"]["net_carry_annual"] = -0.02
    targets, diag = select_margin_hardened_shadow_targets(
        {"NVDA": 1e-6, "MU": 2e-6}, scores,
        {"NVDA": {"metadata_available": True}, "MU": {"metadata_available": True}},
        {"NVDA": 0.125}, {"NVDA": 0, "MU": 0}, 8,
    )
    assert "NVDA" not in targets
    assert diag["exited"]["NVDA"] == "below_exit_floor"


def test_margin_hardened_shadow_scores_exit_when_entry_depth_exceeds_cap():
    from scripts.binance_hl_carry_paper import select_margin_hardened_shadow_targets, select_net_capacity_shadow_targets

    trailing = {"NVDA": 0.000001}
    liquidity = {"NVDA": {"spot_complete": True, "perp_complete": True, "entry_two_leg_cost_bps": 100.0}}
    forecasts = {"NVDA": {"metadata_available": True, "max_leverage": 10, "only_isolated": False}}
    _, scores = select_net_capacity_shadow_targets(trailing, liquidity, forecasts, 8)
    assert "NVDA" in scores
    assert not scores["NVDA"]["entry_impact_allowed"]
    targets, diag = select_margin_hardened_shadow_targets(
        trailing, scores, forecasts, {"NVDA": 0.125}, {"NVDA": 0}, 8
    )
    assert "NVDA" not in targets
    assert diag["exited"]["NVDA"] == "below_exit_floor"


def test_trailing_funding_mean_rejects_stale_settlements():
    funding = pd.DataFrame({
        "time": pd.date_range("2026-12-01 00:00:00", periods=8, freq="h"),
        "funding_rate": [1.0] * 8,
    })
    boundary = pd.Timestamp("2026-12-01 11:00:00")
    assert np.isnan(trailing_settled_funding_mean(funding, boundary, events=4, min_events=4))


def test_margin_hardened_shadow_does_not_enter_above_impact_cap():
    from scripts.binance_hl_carry_paper import select_margin_hardened_shadow_targets

    scores = {"NVDA": {"net_carry_annual": 0.02, "entry_impact_allowed": False}}
    targets, _ = select_margin_hardened_shadow_targets(
        {"NVDA": 0.00001}, scores,
        {"NVDA": {"metadata_available": True}}, {}, {"NVDA": 0}, 8,
    )
    assert targets == {}

def test_recorded_dividend_atom_is_not_double_counted(tmp_path):
    import pandas as pd
    from scripts.validate_binance_samevenue_carry import load_pair

    root = tmp_path
    (root / "binance_bstock_candles").mkdir()
    (root / "binance_equity_futures").mkdir()
    idx = pd.date_range("2026-10-08 23:00", periods=3, freq="h")
    spot = pd.DataFrame({"date": idx, "open": [100.0, 100.0, 100.0], "close": [100.0, 100.0, 100.0]})
    spot.to_csv(root / "binance_bstock_candles" / "nvdabusdt_1h.csv", index=False)
    perp = pd.DataFrame({"open_time": [int(x.timestamp() * 1000) for x in idx], "open": [100.0, 100.0, 100.0], "close": [100.0, 100.0, 100.0]})
    perp.to_csv(root / "binance_equity_futures" / "nvdausdt_1h.csv", index=False)
    atom_ms = int(pd.Timestamp("2026-10-09 00:00:01", tz="UTC").timestamp() * 1000)
    regular_ms = int(pd.Timestamp("2026-10-09 00:00:00", tz="UTC").timestamp() * 1000) + 1
    funding = pd.DataFrame({"calc_time": [regular_ms, atom_ms], "last_funding_rate": [-0.0001, -0.0025]})
    funding.to_csv(root / "binance_equity_futures" / "nvdausdt_funding.csv", index=False)
    events = {"NVDA": [{"cash_amount_usd": 0.25, "special_funding_time": "2026-10-09T00:00:00+00:00"}]}
    panel, _ = load_pair(root, "NVDA", dividend_events=events)
    assert panel["fund"].sum() == pytest.approx(-0.0001)
    assert panel["special_fund_event"].iloc[1] == pytest.approx(-0.0025)
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns
    out = fixed_quantity_step_returns(panel, dividend_events=events["NVDA"], dividend_withholding_rate=0.30)
    # The recorded atom is excluded from ordinary funding, then the gross/net event
    # economics are represented once in dividend_ret. With equal quantities and price
    # one, only the 30% withholding leakage remains.
    assert out["dividend_ret"].sum() == pytest.approx(-0.00075)


def test_hold_reinvested_dividend_units_create_residual_long_mismatch():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 100.0, 100.0, 110.0],
        "perp": [100.0, 100.0, 100.0, 110.0],
        "fund": [0.0, 0.0, 0.0, 0.0],
    }, index=idx)
    event = {"symbol": "NVDA", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event], dividend_mode="hold_reinvested")
    # 0.01 initial units receive 0.007 net dividend value; at price 100 this adds
    # 0.00007 spot units without increasing the perp short.
    assert out["hedge_unit_mismatch"].iloc[-1] == pytest.approx(0.00007)
    assert out["price_ret"].iloc[-1] == pytest.approx(0.0007)
    assert out["dividend_ret"].sum() == pytest.approx(-0.003)


def test_short_rebalance_restores_unit_hedge_and_scales_future_funding():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 100.0, 100.0, 100.0],
        "perp": [100.0, 100.0, 100.0, 100.0],
        "fund": [0.0, 0.0, 0.0, 0.01],
    }, index=idx)
    event = {"symbol": "NVDA", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event], dividend_mode="short_rebalance")
    assert out["hedge_unit_mismatch"].iloc[-1] == pytest.approx(0.0)
    assert out["perp_qty"].iloc[-1] == pytest.approx(0.01007)
    assert out["funding_ret"].iloc[-1] == pytest.approx(0.01007)


def test_default_dividend_mode_remains_immediate_sell_rebalance():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 100.0, 100.0, 110.0],
        "perp": [100.0, 100.0, 100.0, 110.0],
        "fund": [0.0, 0.0, 0.0, 0.0],
    }, index=idx)
    event = {"symbol": "NVDA", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event])
    assert out["spot_qty"].iloc[-1] == pytest.approx(0.01)
    assert out["hedge_unit_mismatch"].iloc[-1] == pytest.approx(0.0)
    assert out["price_ret"].iloc[-1] == pytest.approx(0.0)


def test_hold_reinvested_units_participate_in_settlement_candle():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 100.0, 110.0, 110.0],
        "perp": [100.0, 100.0, 110.0, 110.0],
        "spot_open": [100.0, 100.0, 100.0, 110.0],
        "perp_open": [100.0, 100.0, 100.0, 110.0],
        "fund": [0.0, 0.0, 0.0, 0.0],
    }, index=idx)
    event = {"symbol": "NVDA", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event], dividend_mode="hold_reinvested")
    assert out["price_ret"].iloc[2] == pytest.approx(0.0007)
    assert out["price_ret"].iloc[3] == pytest.approx(0.0)


def test_short_rebalance_cancels_matching_settlement_candle_moves():
    from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns

    idx = pd.date_range("2026-12-06 23:00", periods=4, freq="h")
    panel = pd.DataFrame({
        "spot": [100.0, 100.0, 110.0, 110.0],
        "perp": [100.0, 100.0, 105.0, 105.0],
        "spot_open": [100.0, 100.0, 100.0, 110.0],
        "perp_open": [100.0, 100.0, 100.0, 105.0],
        "fund": [0.0, 0.0, 0.0, 0.0],
    }, index=idx)
    event = {"symbol": "NVDA", "cash_amount_usd": 1.0, "special_funding_time": "2026-12-07 01:00:00"}
    out = fixed_quantity_step_returns(panel, dividend_events=[event], dividend_mode="short_rebalance")
    baseline = fixed_quantity_step_returns(panel, dividend_events=[event])
    assert out["price_ret"].iloc[2] - baseline["price_ret"].iloc[2] == pytest.approx(0.00035)
    assert out["price_ret"].iloc[3] - baseline["price_ret"].iloc[3] == pytest.approx(0.0)
