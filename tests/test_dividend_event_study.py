import json

import pandas as pd

from scripts.analyze_dividend_event_study import analyze_dividend_events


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
