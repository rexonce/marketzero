import json

from scripts.binance_live_basis_gate import evaluate_basis_gate, load_live_basis_quotes, synchronized_quote_at


def rows_for_basis(basis_bps, start_ms, count, step_ms=60_000):
    spots = []
    perps = []
    for i in range(count):
        ms = start_ms + i * step_ms
        spot_bid = 100.0
        spot_ask = 100.02
        spot_mid = (spot_bid + spot_ask) / 2.0
        perp_mid = spot_mid * (1.0 + basis_bps / 10_000.0)
        perp_bid = perp_mid - 0.01
        perp_ask = perp_mid + 0.01
        spots.append({"ms": ms, "bid": spot_bid, "ask": spot_ask})
        perps.append({"ms": ms + 300, "bid": perp_bid, "ask": perp_ask})
    return spots, perps


def test_synchronized_quote_rejects_stale_or_crossed_inputs():
    spots = [{"ms": 10_000, "bid": 100.0, "ask": 100.1}]
    perps = [{"ms": 5_000, "bid": 100.2, "ask": 100.3}]
    assert synchronized_quote_at(spots, perps, 10_000, max_age_ms=2_000) is None


def test_basis_gate_passes_rising_positive_basis_and_rejects_flat_basis():
    start = 1_800_000_000_000
    asof = start + 60 * 60_000 + 1_000
    spots, perps = rows_for_basis(5.0, start, 61)
    # Make only the current minute elevated above the trailing median.
    perps[-1] = {**perps[-1], "bid": perps[-1]["bid"] * 1.0001, "ask": perps[-1]["ask"] * 1.0001}
    quotes = {"NVDA": {"spot": spots, "perp": perps}}
    result = evaluate_basis_gate(quotes, ["NVDA"], asof, step_ms=60_000, min_points=20, min_increment_bps=0.25)
    row = result["symbols"]["NVDA"]
    assert row["pass"] is True
    assert row["current_minus_trailing_median_bps"] > 0.25

    flat_spots, flat_perps = rows_for_basis(5.0, start, 61)
    flat = evaluate_basis_gate({"NVDA": {"spot": flat_spots, "perp": flat_perps}}, ["NVDA"], asof, step_ms=60_000, min_points=20)
    assert flat["symbols"]["NVDA"]["pass"] is False


def test_live_quote_loader_uses_receive_time_and_symbol_subset(tmp_path):
    end_ms = 1_797_389_200_000
    ts = end_ms - 10 * 60_000
    stamp = __import__("pandas").to_datetime(ts, unit="ms", utc=True).floor("h").strftime("%Y%m%d_%H")
    fut_dir = tmp_path / "binance_execution_stream"
    spot_dir = tmp_path / "binance_spot_execution_stream"
    fut_dir.mkdir()
    spot_dir.mkdir()
    fut_row = {
        "recv_unix": ts / 1000.0,
        "event": "bookTicker",
        "symbol": "NVDAUSDT",
        "data": {"b": "101", "a": "101.1", "B": "1", "A": "1"},
    }
    (fut_dir / f"binance_execution_stream_{stamp}.jsonl").write_text(json.dumps(fut_row, separators=(",", ":")) + "\n")
    spot_row = {
        "recv_ms": ts + 100,
        "type": "spot_book_ticker",
        "symbols": {"NVDA": {"bid": 100.0, "ask": 100.1, "bid_qty": 1, "ask_qty": 1}},
    }
    (spot_dir / f"binance_spot_execution_stream_{stamp}.jsonl").write_text(json.dumps(spot_row, separators=(",", ":")) + "\n")
    loaded = load_live_basis_quotes(tmp_path, ["NVDA"], end_ms, 60 * 60_000)
    assert loaded["NVDA"]["perp"][0]["ms"] == ts
    assert loaded["NVDA"]["spot"][0]["ms"] == ts + 100


def test_freeze_timing_guard_rejects_boundary_or_later_timestamps():
    import pandas as pd
    import pytest
    from scripts.freeze_binance_funding_forecast_shadow import require_before_boundary, utc_epoch_ms

    boundary = pd.Timestamp("2026-12-16T08:00:00")
    require_before_boundary(utc_epoch_ms(boundary) - 1, boundary, "test timestamp")
    with pytest.raises(ValueError, match="causally before"):
        require_before_boundary(utc_epoch_ms(boundary), boundary, "test timestamp")
