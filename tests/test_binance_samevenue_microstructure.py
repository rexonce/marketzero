import json
import subprocess
import sys

from scripts.analyze_binance_samevenue_microstructure import analyze_samevenue_microstructure


def write_futures(path):
    rows = []
    for sec in range(10):
        rows.append({
            "recv_unix": 1000.0 + sec,
            "event": "bookTicker",
            "symbol": "NVDAUSDT",
            "data": {"b": str(101.0 + sec * 0.01), "a": str(101.02 + sec * 0.01), "B": "10", "A": "10"},
        })
        rows.append({
            "recv_unix": 1000.0 + sec,
            "event": "markPriceUpdate",
            "symbol": "NVDAUSDT",
            "data": {"p": str(101.01 + sec * 0.01), "i": "101.0", "r": "0.0001", "T": "2000000"},
        })
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_spot(path):
    rows = []
    for sec in range(10):
        bid = 100.0 + sec * 0.01
        rows.append({
            "recv_ms": (1000 + sec) * 1000,
            "type": "spot_book_ticker",
            "symbols": {"NVDA": {"bid": bid, "ask": bid + 0.02, "bid_qty": 5, "ask_qty": 5, "mid": bid + 0.01, "spread_bps": 2.0}},
        })
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_microstructure_summary_pairs_and_computes_statistics(tmp_path):
    fut = tmp_path / "fut.jsonl"
    spot = tmp_path / "spot.jsonl"
    write_futures(fut)
    write_spot(spot)
    result = analyze_samevenue_microstructure([fut], [spot], ["NVDA"], [2])
    out = result["symbols"]["NVDA"]
    assert out["paired_seconds"] == 10
    assert out["mean_funding_bps_per_event"] == 1.0
    assert out["latest_funding_bps_per_event"] == 1.0
    assert out["positive_funding_fraction"] == 1.0
    assert out["median_perp_spot_basis_bps"] is not None
    assert out["estimated_topbook_roundtrip_cost_bps"] is not None
    assert "basis_corr_spot_fwd_2s" in out
    assert "median_executable_entry_basis_bps" in out
    assert "conservative_roundtrip_mean_2s_bps" in out
    assert "executable_entry_basis_corr_roundtrip_2s" in out


def test_missing_inputs_and_strict_empty_cli(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    result = analyze_samevenue_microstructure([empty], [empty], ["NVDA"], [2])
    assert result["symbols"] == {}
    completed = subprocess.run([
        sys.executable,
        "scripts/analyze_binance_samevenue_microstructure.py",
        "--futures-paths", str(empty),
        "--spot-paths", str(empty),
    ], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    parsed = json.loads(completed.stdout)
    assert parsed["research_only"] is True
    json.dumps(parsed, allow_nan=False)

def test_visible_depth_roundtrip_cost_and_completeness(tmp_path):
    fut = tmp_path / "fut.jsonl"
    spot = tmp_path / "spot.jsonl"
    write_futures(fut)
    write_spot(spot)
    # Add one causally prior future depth snapshot and one spot depth snapshot.
    with open(fut, "a") as handle:
        handle.write(json.dumps({
            "recv_unix": 1000.1, "event": "depthUpdate", "symbol": "NVDAUSDT",
            "data": {"b": [["101", "10"], ["100.9", "10"]], "a": [["101.1", "10"], ["101.2", "10"]]},
        }) + "\n")
    with open(spot, "a") as handle:
        handle.write(json.dumps({
            "recv_ms": 1000100, "type": "spot_depth20", "symbol": "NVDA",
            "bids": [["100", "20"], ["99.9", "20"]], "asks": [["100.1", "20"], ["100.2", "20"]],
        }) + "\n")
    result = analyze_samevenue_microstructure([fut], [spot], ["NVDA"], [2])
    out = result["symbols"]["NVDA"]
    assert out["episodes"] == 1
    assert out["median_visible_roundtrip_1000_bps"] is not None
    assert out["visible_roundtrip_1000_complete_fraction"] in {0.0, 1.0}

def test_quote_only_futures_logs_do_not_crash(tmp_path):
    fut = tmp_path / "fut.jsonl"
    spot = tmp_path / "spot.jsonl"
    write_futures(fut)
    rows = [json.loads(line) for line in fut.read_text().splitlines() if json.loads(line)["event"] != "markPriceUpdate"]
    fut.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_spot(spot)
    result = analyze_samevenue_microstructure([fut], [spot], ["NVDA"], [2])
    out = result["symbols"]["NVDA"]
    assert out["paired_seconds"] == 10
    assert out["mean_funding_bps_per_event"] is None


def test_mark_forward_fills_across_quote_only_seconds(tmp_path):
    fut = tmp_path / "fut.jsonl"
    spot = tmp_path / "spot.jsonl"
    write_futures(fut)
    rows = []
    for line in fut.read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "markPriceUpdate" and int(row["recv_unix"]) != 1000:
            continue
        rows.append(row)
    fut.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_spot(spot)
    result = analyze_samevenue_microstructure([fut], [spot], ["NVDA"], [2])
    out = result["symbols"]["NVDA"]
    assert out["paired_seconds"] == 10
    assert out["mean_funding_bps_per_event"] == 1.0

def test_topbook_cost_is_unit_consistent_when_perp_is_cheap(tmp_path):
    fut = tmp_path / "fut.jsonl"
    spot = tmp_path / "spot.jsonl"
    write_futures(fut)
    rows = []
    for line in fut.read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "bookTicker":
            row["data"]["b"] = "89.94"
            row["data"]["a"] = "90.00"
        rows.append(row)
    fut.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_spot(spot)
    result = analyze_samevenue_microstructure([fut], [spot], ["NVDA"], [2])
    out = result["symbols"]["NVDA"]
    independent_notional_cost = 2.0 * (
        (0.02 / 100.0) * 10_000.0 + (0.06 / 89.97) * 10_000.0
    )
    assert out["estimated_topbook_roundtrip_cost_bps"] < independent_notional_cost

def test_future_value_by_second_respects_time_gaps():
    import pandas as pd
    from scripts.analyze_binance_samevenue_microstructure import future_value_by_second
    frame = pd.DataFrame({"second": [1, 2, 4, 5], "x": [10.0, 20.0, 40.0, 50.0]})
    assert pd.isna(future_value_by_second(frame, "x", 2).iloc[0])
    assert future_value_by_second(frame, "x", 2).iloc[1] == 40.0
    assert pd.isna(future_value_by_second(frame, "x", 2).iloc[2])
    assert pd.isna(future_value_by_second(frame, "x", 2).iloc[3])
