import json

import pandas as pd

from scripts.analyze_dividend_event_study import analyze_dividend_events, close_at_or_before_boundary, evaluate_window


def write_inputs(root):
    times = pd.date_range("2026-10-01", periods=24 * 30, freq="h", tz="UTC")
    spot = pd.DataFrame({"open_time": (times.view("int64") // 10**6).astype(int), "close": 100.0})
    hl = pd.DataFrame({"t": (times.view("int64") // 10**6).astype(int), "c": 100.0})
    funding = pd.DataFrame({
        "time": times.strftime("%Y-%m-%d %H:%M:%S"),
        "funding_rate": 0.000001,
        "premium": 0.0,
    })
    (root / "binance_bstock_candles").mkdir(parents=True)
    (root / "hyperliquid_candles").mkdir(parents=True)
    (root / "hyperliquid_funding").mkdir(parents=True)
    spot.to_csv(root / "binance_bstock_candles" / "xyzbusdt_1h.csv", index=False)
    hl.to_csv(root / "hyperliquid_candles" / "xyz_xyz_1h.csv", index=False)
    funding.to_csv(root / "hyperliquid_funding" / "xyz_xyz_funding.csv", index=False)


def test_control_adjusted_event_study_isolates_dividend_capture(tmp_path):
    write_inputs(tmp_path)
    events = [{"symbol": "XYZ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0}]
    result = analyze_dividend_events(events, tmp_path)
    row = result["events"][0]
    # Flat prices make the raw event and control hedge residuals purely funding.
    # Subtracting controls therefore isolates the incremental dividend term rather
    # than counting recurring structural funding as dividend alpha.
    assert row["event_funding_rows"] == 48
    assert row["excess_before_dividend_bp"] == 0.0
    assert row["net70_excess_bp"] == 70.0
    assert row["gross_excess_bp"] == 100.0
    assert result["summary"]["net70_excess_bp"]["mean"] == 70.0


def test_missing_candles_are_reported_not_zeroed(tmp_path):
    events = [{"symbol": "XYZ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0}]
    result = analyze_dividend_events(events, tmp_path)
    assert result["events"] == []
    assert result["missing"][0]["reason"] == "missing spot or Hyperliquid candles"



def hourly_frames(values, start="2026-12-01 22:00"):
    times = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    frame = pd.DataFrame({"close": values}, index=times)
    return frame


def test_boundary_close_uses_prior_fully_closed_candle_not_future_close():
    frame = hourly_frames([10.0, 11.0, 12.0, 13.0], "2026-12-01 22:00")
    target = pd.Timestamp("2026-12-02 00:00", tz="UTC")
    assert close_at_or_before_boundary(frame, "close", target) == 11.0


def test_funding_uses_perp_settlement_mark_not_entry_spot_notional():
    times = pd.date_range("2026-12-01 23:00", periods=2, freq="h", tz="UTC")
    spot = pd.DataFrame({"close": [100.0, 100.0]}, index=times)
    hl = pd.DataFrame({"c": [200.0, 200.0]}, index=times)
    funding = pd.DataFrame({"funding_rate": [0.001]}, index=[pd.Timestamp("2026-12-02 00:00", tz="UTC")])
    result = evaluate_window(
        spot, hl, funding,
        pd.Timestamp("2026-12-02 00:00", tz="UTC"),
        pd.Timestamp("2026-12-02 01:00", tz="UTC"),
    )
    assert result["incomplete"] is False
    assert result["funding_rows"] == 1
    assert result["funding_bp"] == 20.0


def test_missing_settlement_makes_window_incomplete_not_zero():
    times = pd.date_range("2026-12-01 23:00", periods=2, freq="h", tz="UTC")
    spot = pd.DataFrame({"close": [100.0, 100.0]}, index=times)
    hl = pd.DataFrame({"c": [100.0, 100.0]}, index=times)
    result = evaluate_window(
        spot, hl, pd.DataFrame(columns=["funding_rate"]),
        pd.Timestamp("2026-12-02 00:00", tz="UTC"),
        pd.Timestamp("2026-12-02 01:00", tz="UTC"),
    )
    assert result["incomplete"] is True


def test_duplicate_event_captures_are_counted_once_and_no_control_does_not_crash(tmp_path):
    write_inputs(tmp_path)
    older = {"symbol": "XYZ", "ex_date": "2026-10-15", "cash_amount_usd": 0.9, "captured_utc": "2026-10-01T00:00:00+00:00"}
    newer = {"symbol": "XYZ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0, "captured_utc": "2026-10-02T00:00:00+00:00"}
    result = analyze_dividend_events([older, newer], tmp_path, control_shift_days=(30,))
    assert len(result["events"]) == 1
    assert result["events"][0]["cash_amount_usd"] == 1.0
    assert result["events"][0]["control_count"] == 0
    assert "net70_excess_bp" not in result["events"][0]



def test_boundary_funding_includes_entry_settlement_and_excludes_exit_settlement():
    times = pd.date_range("2026-12-01 22:00", periods=4, freq="h", tz="UTC")
    spot = pd.DataFrame({"close": 100.0}, index=times)
    hl = pd.DataFrame({"c": 100.0}, index=times)
    funding = pd.DataFrame(
        {"funding_rate": [0.001, 0.001]},
        index=[
            pd.Timestamp("2026-12-02 00:00:00.051000", tz="UTC"),
            pd.Timestamp("2026-12-02 01:00:00.051000", tz="UTC"),
        ],
    )
    result = evaluate_window(
        spot, hl, funding,
        pd.Timestamp("2026-12-02 00:00", tz="UTC"),
        pd.Timestamp("2026-12-02 01:00", tz="UTC"),
    )
    assert result["incomplete"] is False
    assert result["funding_rows"] == 1
    assert result["funding_bp"] == 10.0


def test_offhour_boundary_uses_latest_previously_closed_candle():
    frame = hourly_frames([10.0, 11.0, 12.0], "2026-12-01 22:00")
    target = pd.Timestamp("2026-12-02 00:30", tz="UTC")
    # The candle opening at 00:00 is still open; the 23:00 candle closed at 00:00.
    assert close_at_or_before_boundary(frame, "close", target) == 11.0


def test_etf_without_explicit_processing_time_is_not_given_equity_clock(tmp_path):
    write_inputs(tmp_path)
    events = [{"symbol": "QQQ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0}]
    result = analyze_dividend_events(events, tmp_path)
    assert result["events"] == []
    assert result["missing"][0]["reason"] == "missing spot or Hyperliquid candles"

    # Once candles exist, product-type uncertainty is the explicit blocker.
    import shutil
    shutil.copy(tmp_path / "binance_bstock_candles" / "xyzbusdt_1h.csv", tmp_path / "binance_bstock_candles" / "qqqbusdt_1h.csv")
    shutil.copy(tmp_path / "hyperliquid_candles" / "xyz_xyz_1h.csv", tmp_path / "hyperliquid_candles" / "xyz_qqq_1h.csv")
    shutil.copy(tmp_path / "hyperliquid_funding" / "xyz_xyz_funding.csv", tmp_path / "hyperliquid_funding" / "xyz_qqq_funding.csv")
    result = analyze_dividend_events(events, tmp_path)
    assert result["events"] == []
    assert result["missing"][0]["reason"] == "unknown ETF/fund venue processing time"


def test_newer_missing_rate_does_not_erase_older_usable_capture(tmp_path):
    write_inputs(tmp_path)
    usable = {"symbol": "XYZ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0, "captured_utc": "2026-10-01T00:00:00+00:00"}
    missing_rate = {"symbol": "XYZ", "ex_date": "2026-10-15", "captured_utc": "2026-10-02T00:00:00+00:00"}
    result = analyze_dividend_events([usable, missing_rate], tmp_path)
    assert len(result["events"]) == 1
    assert result["events"][0]["cash_amount_usd"] == 1.0

    result = analyze_dividend_events([missing_rate], tmp_path)
    assert result["events"] == []
    assert result["missing"][0]["reason"] == "missing dividend rate"



def test_duplicate_timed_etf_notice_preserves_processing_time(tmp_path):
    write_inputs(tmp_path)
    import shutil
    shutil.copy(tmp_path / "binance_bstock_candles" / "xyzbusdt_1h.csv", tmp_path / "binance_bstock_candles" / "qqqbusdt_1h.csv")
    shutil.copy(tmp_path / "hyperliquid_candles" / "xyz_xyz_1h.csv", tmp_path / "hyperliquid_candles" / "xyz_qqq_1h.csv")
    shutil.copy(tmp_path / "hyperliquid_funding" / "xyz_xyz_funding.csv", tmp_path / "hyperliquid_funding" / "xyz_qqq_funding.csv")
    timed = {
        "symbol": "QQQ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0,
        "captured_utc": "2026-10-01T00:00:00+00:00", "process_time_utc": "2026-10-15T01:00:00+00:00",
    }
    untimed_newer = {"symbol": "QQQ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0, "captured_utc": "2026-10-02T00:00:00+00:00"}
    result = analyze_dividend_events([timed, untimed_newer], tmp_path)
    assert len(result["events"]) == 1
    assert result["events"][0]["symbol"] == "QQQ"



def test_existing_process_time_is_not_overridden_by_duplicate_reference_time(tmp_path):
    write_inputs(tmp_path)
    import shutil
    shutil.copy(tmp_path / "binance_bstock_candles" / "xyzbusdt_1h.csv", tmp_path / "binance_bstock_candles" / "qqqbusdt_1h.csv")
    shutil.copy(tmp_path / "hyperliquid_candles" / "xyz_xyz_1h.csv", tmp_path / "hyperliquid_candles" / "xyz_qqq_1h.csv")
    shutil.copy(tmp_path / "hyperliquid_funding" / "xyz_xyz_funding.csv", tmp_path / "hyperliquid_funding" / "xyz_qqq_funding.csv")
    process_timed = {
        "symbol": "QQQ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0,
        "captured_utc": "2026-10-02T00:00:00+00:00", "process_time_utc": "2026-10-15T01:00:00+00:00",
    }
    reference_timed = {
        "symbol": "QQQ", "ex_date": "2026-10-15", "cash_amount_usd": 1.0,
        "captured_utc": "2026-10-01T00:00:00+00:00", "reference_time_utc": "2026-10-15T00:30:00+00:00",
    }
    result = analyze_dividend_events([process_timed, reference_timed], tmp_path)
    assert len(result["events"]) == 1
    # A half-hour off-hour reference would use a stale candle; exact 01:00 processing uses the complete one.
    assert result["events"][0]["event_funding_rows"] == 48
