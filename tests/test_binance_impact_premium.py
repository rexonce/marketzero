import json
import subprocess
import sys

import pytest

from scripts.analyze_binance_impact_premium import analyze_impact_premium, impact_price, instantaneous_premium


def write_depth(path):
    rows = []
    for idx, ms in enumerate([1_000_000, 1_000_500, 1_001_000]):
        rows.append({
            "event": "depthUpdate",
            "symbol": "NVDAUSDT",
            "data": {
                "E": ms,
                "b": [["99.9", "20"], ["99.8", "20"]],
                "a": [["100.1", "20"], ["100.2", "20"]],
            },
        })
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_marks(path):
    rows = []
    for ms in [999_500, 1_000_000, 1_000_500, 1_001_000]:
        rows.append({
            "event": "markPriceUpdate",
            "symbol": "NVDAUSDT",
            "data": {"E": ms, "p": "100.0", "i": "99.95", "r": "0.0001", "T": "2000000"},
        })
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_impact_price_and_formula():
    price, coverage = impact_price([["99.9", "20"], ["99.8", "20"]], "bid", 1000.0)
    assert coverage == pytest.approx(1.0)
    assert price == pytest.approx(99.9)
    partial, partial_coverage = impact_price([["99.9", "1"]], "bid", 1000.0)
    assert partial == pytest.approx(99.9)
    assert partial_coverage == pytest.approx(0.0999)
    assert instantaneous_premium(100.2, 100.4, 100.0) == pytest.approx(0.002)
    assert instantaneous_premium(99.6, 99.8, 100.0) == pytest.approx(-0.002)
    assert instantaneous_premium(99.9, 100.1, 100.0) == 0.0


def test_analyzer_aligns_depth_to_prior_mark(tmp_path):
    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    write_depth(depth)
    write_marks(marks)
    result = analyze_impact_premium([depth], [marks], ["NVDA"], imn_usd=1000.0, tolerance_ms=500)
    out = result["symbols"]["NVDA"]
    assert out["depth_rows"] == 3
    assert out["valid_rows"] == 3
    assert out["latest_funding_bps_per_event"] == pytest.approx(1.0)
    assert 0.0 < out["mean_impact_bid_coverage"] <= 1.0


def test_strict_empty_cli(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    completed = subprocess.run([
        sys.executable,
        "scripts/analyze_binance_impact_premium.py",
        "--depth-paths", str(empty),
        "--mark-paths", str(empty),
    ], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    parsed = json.loads(completed.stdout)
    assert parsed["research_only"] is True
    json.dumps(parsed, allow_nan=False)

def test_zero_interest_deadband_transform():
    from scripts.analyze_binance_impact_premium import funding_after_deadband
    import pandas as pd
    out = funding_after_deadband(pd.Series([0.0004, 0.0006, -0.0006, 0.0012]))
    assert list(out) == pytest.approx([0.0, 0.0001, -0.0001, 0.0007])
    offhours = funding_after_deadband(pd.Series([0.0012]), coefficient=0.5)
    assert list(offhours) == pytest.approx([0.0001])

def test_later_arriving_mark_with_earlier_exchange_time_does_not_leak(tmp_path):
    depth = tmp_path / "depth.jsonl"
    marks = tmp_path / "marks.jsonl"
    depth.write_text(json.dumps({
        "recv_unix": 1000.0,
        "event": "depthUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": 1_000_000, "b": [["99.9", "20"]], "a": [["100.1", "20"]]},
    }) + "\n")
    marks.write_text(json.dumps({
        "recv_unix": 1000.7,
        "event": "markPriceUpdate",
        "symbol": "NVDAUSDT",
        "data": {"E": 999_500, "p": "100", "i": "100", "r": "0.0001", "T": "2000000"},
    }) + "\n")
    result = analyze_impact_premium([depth], [marks], ["NVDA"], imn_usd=100.0, tolerance_ms=500)
    assert result["symbols"] == {}
