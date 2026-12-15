import pandas as pd
import pytest

from scripts.analyze_dividend_basis_drift import basis_frame, summarize_adjusted


def test_basis_and_peer_adjustment_are_computed_per_minute():
    spot = pd.DataFrame({"minute": [pd.Timestamp("2026-01-01T00:00Z")], "AVGO": [100.0], "MU": [200.0], "AMD": [50.0]})
    hl = pd.DataFrame({"minute": [pd.Timestamp("2026-01-01T00:00Z")], "AVGO": [99.0], "MU": [198.0], "AMD": [49.8]})
    frame = basis_frame(spot, hl)
    assert frame.iloc[0]["AVGO"] == pytest.approx(-100.0)
    rows, summary = summarize_adjusted(frame, "AVGO", ["MU", "AMD"])
    assert summary["status"] == "ok"


def test_peer_adjustment_summary_uses_median_of_available_peers():
    minutes = pd.date_range("2026-01-01", periods=3, freq="min", tz="UTC")
    frame = pd.DataFrame({
        "minute": minutes,
        "AVGO": [-10.0, -12.0, -14.0],
        "MU": [-20.0, -20.0, -20.0],
        "AMD": [-16.0, -16.0, -16.0],
        "NVDA": [-15.0, -15.0, -15.0],
    })
    _rows, summary = summarize_adjusted(frame, "AVGO", ["MU", "AMD", "NVDA"])
    assert summary["status"] == "ok"
    assert summary["latest_peer_median_basis_bps"] == pytest.approx(-16.0)
    assert summary["latest_peer_adjusted_basis_bps"] == pytest.approx(2.0)


def test_strict_json_rows_replace_nan_with_none():
    import json
    import numpy as np
    minutes = pd.date_range("2026-01-01", periods=3, freq="min", tz="UTC")
    frame = pd.DataFrame({
        "minute": minutes,
        "AVGO": [-10.0, np.nan, -14.0],
        "MU": [-20.0, -20.0, -20.0],
        "AMD": [-16.0, -16.0, -16.0],
        "NVDA": [-15.0, -15.0, -15.0],
    })
    rows, _summary = summarize_adjusted(frame, "AVGO", ["MU", "AMD", "NVDA"])
    clean_rows = rows.astype(object).where(pd.notna(rows), None).to_dict("records")
    json.dumps(clean_rows, allow_nan=False, default=str)
    assert clean_rows[1]["AVGO"] is None


def test_load_spot_minutes_is_time_ordered(tmp_path):
    import json
    from scripts.analyze_dividend_basis_drift import load_spot_minutes

    path = tmp_path / "tape.jsonl"
    rows = [
        {"type": "spot_book_ticker", "ts": "2026-01-01T00:02:00Z", "symbols": {"AVGO": {"mid": 102.0}}},
        {"type": "spot_book_ticker", "ts": "2026-01-01T00:01:00Z", "symbols": {"AVGO": {"mid": 101.0}}},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    out = load_spot_minutes([path], {"AVGO"})
    assert list(out["minute"]) == sorted(out["minute"])
