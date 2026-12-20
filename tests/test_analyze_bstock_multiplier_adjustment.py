from scripts.analyze_bstock_multiplier_adjustment import analyze_adjustment, classify_ratio


def test_classify_ratio_uses_pre_registered_ranges_with_tolerance():
    forecast = {"forecast_increment_bp": {"no_withholding_range": [100.0, 110.0], "withholding_30pct_range": [70.0, 77.0]}}
    assert classify_ratio(105.0, forecast)["classification"] == "consistent_with_near_zero_withholding"
    assert classify_ratio(74.0, forecast)["classification"] == "consistent_with_30pct_withholding"
    assert classify_ratio(90.0, forecast)["classification"] == "outside_pre_registered_withholding_ranges"


def test_classify_ratio_uses_pre_registered_dilution_points():
    forecast = {"forecast_increment_bp": {
        "no_withholding_range": [100.0, 110.0],
        "withholding_30pct_range": [70.0, 77.0],
        "gross_global_dilution_point": 92.0,
        "withheld30_global_dilution_point": 64.0,
    }}
    assert classify_ratio(93.0, forecast)["classification"] == "consistent_with_gross_global_dilution"
    assert classify_ratio(65.0, forecast)["classification"] == "consistent_with_withheld30_global_dilution"


def test_analyze_adjustment_computes_exact_increment_and_pending_lead(tmp_path):
    start_ms = 0
    end_ms = 10_000_000
    exact = [{
        "event_type": "bstock_multiplier_exact_event",
        "symbol": "MUU",
        "effective_at_unix": 5,
        "effective_at_utc": "1970-01-01T00:00:05+00:00",
        "block_unix": 4,
        "block_utc": "1970-01-01T00:00:04+00:00",
        "block_number": 1,
        "transaction_hash": "0xabc",
        "old_multiplier": 1.0,
        "new_multiplier": 1.02,
    }]
    snapshots = [{
        "captured_ms": 3_000,
        "captured_utc": "1970-01-01T00:00:03+00:00",
        "symbols": {"MUU": {"ui_multiplier": 1.0, "pending_multiplier": 1.02, "pending_effective_at_unix": 5}},
    }]
    rows = analyze_adjustment("MUU", exact, snapshots, [], tmp_path / "futures", tmp_path / "spot", start_ms, end_ms)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "analyzed"
    assert abs(row["exact_multiplier_increment_bp"] - 200.0) < 1e-12
    assert row["schedule_lag_secs"] == 1
    assert row["pending_public_lead_secs"] == 2
    assert row["first_pending_evidence"]["first_seen_ms"] == 3_000
    assert len(row["price_basis_snapshots"]) == 6
