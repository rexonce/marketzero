import json
import subprocess
import sys

import pandas as pd

from scripts.analyze_okx_forward_funding_forecasts import extract_forecast_settlement_events, load_forward_metrics, summarize_events


def write_snapshot(path, ts, assets):
    with open(path, "a") as handle:
        handle.write(json.dumps({"ts": ts, "assets": assets}) + "\n")


def asset(symbol, pred, funding_time, settled, state="settled", interval_hours=8, prev_time=None, next_time=None):
    interval_ms = int(interval_hours * 3600 * 1000)
    return {
        "symbol": symbol,
        "next_funding_rate": pred,
        "funding_time": str(funding_time),
        "prev_funding_time": str(funding_time - interval_ms if prev_time is None else prev_time),
        "next_funding_time": str(funding_time + interval_ms if next_time is None else next_time),
        "settled_funding_rate": settled,
        "settlement_state": state,
    }


def test_extract_pairs_last_preboundary_forecast_with_post_transition_settlement(tmp_path):
    path = tmp_path / "metrics.jsonl"
    midnight = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
    eight = midnight + 8 * 3600 * 1000
    write_snapshot(path, "2026-12-14T22:00:00Z", [asset("XUSDT", 0.001, midnight, 0.0005)])
    write_snapshot(path, "2026-12-14T23:00:00Z", [asset("XUSDT", 0.0009, midnight, 0.0005)])
    write_snapshot(path, "2026-12-15T00:30:00Z", [asset("XUSDT", 0.0002, eight, 0.0007)])
    frame = load_forward_metrics([path])
    events = extract_forecast_settlement_events(frame)
    assert len(events) == 1
    row = events.iloc[0]
    assert row["predicted"] == 0.0009
    assert row["realized"] == 0.0007
    assert abs(row["error"] + 0.0002) < 1e-12


def test_boundary_row_and_processing_state_are_not_accepted(tmp_path):
    path = tmp_path / "metrics.jsonl"
    midnight = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
    eight = midnight + 8 * 3600 * 1000
    write_snapshot(path, "2026-12-14T23:00:00Z", [asset("XUSDT", 0.001, midnight, 0.0005)])
    write_snapshot(path, "2026-12-15T00:00:00Z", [asset("XUSDT", 0.002, midnight, 0.0005)])
    write_snapshot(path, "2026-12-15T00:30:00Z", [asset("XUSDT", 0.0002, eight, 0.0007, state="processing")])
    frame = load_forward_metrics([path])
    assert extract_forecast_settlement_events(frame).empty


def test_recording_gap_does_not_pair_with_later_settlement(tmp_path):
    path = tmp_path / "metrics.jsonl"
    midnight = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
    eight = midnight + 8 * 3600 * 1000
    sixteen = midnight + 16 * 3600 * 1000
    write_snapshot(path, "2026-12-14T23:00:00Z", [asset("XUSDT", 0.001, midnight, 0.0005)])
    write_snapshot(path, "2026-12-15T15:30:00Z", [asset("XUSDT", 0.0002, sixteen, 0.0007)])
    frame = load_forward_metrics([path])
    assert extract_forecast_settlement_events(frame).empty
    write_snapshot(path, "2026-12-15T00:30:00Z", [asset("XUSDT", 0.0002, eight, 0.0007)])
    frame = load_forward_metrics([path])
    assert len(extract_forecast_settlement_events(frame)) == 1


def test_inserted_boundary_is_accepted_when_post_prev_confirms_target(tmp_path):
    path = tmp_path / "metrics.jsonl"
    midnight = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
    four = midnight + 4 * 3600 * 1000
    write_snapshot(path, "2026-12-14T23:00:00Z", [asset("XUSDT", 0.001, midnight, 0.0005)])
    write_snapshot(path, "2026-12-15T00:30:00Z", [asset("XUSDT", 0.0002, four, 0.0007, prev_time=midnight, next_time=four + 4 * 3600 * 1000)])
    frame = load_forward_metrics([path])
    events = extract_forecast_settlement_events(frame)
    assert len(events) == 1
    assert events.iloc[0]["funding_interval_hours"] == 4.0
    assert events.iloc[0]["pairing_evidence"] == "post_prev_funding_time"


def test_unconfirmed_snapshot_does_not_hide_later_verified_settlement(tmp_path):
    path = tmp_path / "metrics.jsonl"
    midnight = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
    four = midnight + 4 * 3600 * 1000
    write_snapshot(path, "2026-12-14T23:00:00Z", [asset("XUSDT", 0.001, midnight, 0.0005)])
    unconfirmed = asset("XUSDT", 0.0002, four, 0.0007, prev_time=0, next_time=0)
    confirmed = asset("XUSDT", 0.0002, four, 0.0007, prev_time=midnight, next_time=four + 4 * 3600 * 1000)
    write_snapshot(path, "2026-12-15T00:30:00Z", [unconfirmed])
    write_snapshot(path, "2026-12-15T00:31:00Z", [confirmed])
    frame = load_forward_metrics([path])
    events = extract_forecast_settlement_events(frame)
    assert len(events) == 1
    assert events.iloc[0]["settlement_snapshot_ms"] == int(pd.Timestamp("2026-12-15T00:31:00Z").timestamp() * 1000)


def test_inserted_boundary_without_post_confirmation_is_not_scored_later(tmp_path):
    path = tmp_path / "metrics.jsonl"
    midnight = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
    four = midnight + 4 * 3600 * 1000
    eight = midnight + 8 * 3600 * 1000
    write_snapshot(path, "2026-12-14T23:00:00Z", [asset("XUSDT", 0.001, midnight, 0.0005)])
    inserted = asset("XUSDT", 0.0002, four, 0.0007, prev_time=0, next_time=0)
    later = asset("XUSDT", 0.0002, eight, 0.0007, prev_time=0, next_time=0)
    write_snapshot(path, "2026-12-15T00:30:00Z", [inserted])
    write_snapshot(path, "2026-12-15T04:30:00Z", [later])
    frame = load_forward_metrics([path])
    assert extract_forecast_settlement_events(frame).empty


def test_summary_strict_json_and_empty_cli(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    completed = subprocess.run(
        [sys.executable, "scripts/analyze_okx_forward_funding_forecasts.py", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["research_only"] is True
    assert result["events"] == 0
    json.dumps(result, allow_nan=False)
