import json
import subprocess
import sys

import pytest
import pandas as pd

from scripts.analyze_crossvenue_forward_snapshots import analyze_crossvenue_snapshots


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for ts, assets in rows:
            handle.write(json.dumps({"ts": ts, "assets": assets}) + "\n")


def asset(symbol, spread, **updates):
    row = {
        "symbol": symbol,
        "okx_hl_instant_spread_ann": spread,
        "cross_basis_bps": -10.0,
        "okx_buy_cost_bps": 1.0,
        "okx_sell_cost_bps": 2.0,
        "hl_buy_cost_bps": 3.0,
        "hl_sell_cost_bps": 4.0,
        "okx_settlement_state": "settled",
        "okx_buy_complete": True,
        "okx_sell_complete": True,
        "hl_buy_complete": True,
        "hl_sell_complete": True,
    }
    row.update(updates)
    return row


def test_crossvenue_analysis_direction_cost_and_breakeven(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [
        ("2026-01-01T00:00:00+00:00", [asset("X", -0.05)]),
        ("2026-01-01T01:00:00+00:00", [asset("X", -0.05)]),
    ])
    result = analyze_crossvenue_snapshots(path)
    row = result["symbols"][0]
    assert row["direction"] == "long_okx_short_hl"
    assert row["selected_roundtrip_cost_bps"] == 10.0
    assert row["selected_convergence_total_cost_bps"] == 20.0
    assert row["breakeven_days_latest_cost"] is not None
    assert row["sign_same_fraction"] == 1.0


def test_crossvenue_analysis_is_strict_json_when_fields_missing(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [("2026-01-01T00:00:00+00:00", [{"symbol": "X"}])])
    result = analyze_crossvenue_snapshots(path)
    assert result["symbols"][0]["error"] == "no funding spread rows"
    missing_cost = tmp_path / "missing.jsonl"
    write_rows(missing_cost, [("2026-01-01T00:00:00+00:00", [{"symbol": "X", "okx_hl_instant_spread_ann": 0.01}])])
    completed = subprocess.run(
        [sys.executable, "scripts/analyze_crossvenue_forward_snapshots.py", str(missing_cost)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_margin_tiers_use_last_valid_values(tmp_path):
    path = tmp_path / "rows.jsonl"
    first = asset("X", -0.05, okx_cross_mmr=0.01, okx_cross_tier_max_size=100.0)
    second = asset("X", -0.05)
    write_rows(path, [
        ("2026-01-01T00:00:00+00:00", [first]),
        ("2026-01-01T01:00:00+00:00", [second]),
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["okx_cross_mmr"] == 0.01
    assert row["okx_cross_tier_max_size"] == 100.0


def test_cli_refuses_to_overwrite_snapshot_input(tmp_path):
    path = tmp_path / "rows.jsonl"
    original = json.dumps({"ts": "2026-01-01T00:00:00+00:00", "assets": [asset("X", -0.05)]}) + "\n"
    path.write_text(original)
    completed = subprocess.run(
        [sys.executable, "scripts/analyze_crossvenue_forward_snapshots.py", str(path), "--out", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert path.read_text() == original


def test_incomplete_visible_book_suppresses_breakeven(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [("2026-01-01T00:00:00+00:00", [asset("X", -0.05, hl_buy_complete=False)])])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["visible_book_complete"] is False
    assert row["partial_visible_roundtrip_cost_bps"] == 10.0
    assert row["selected_roundtrip_cost_bps"] is None
    assert row["breakeven_days_latest_cost"] is None


def test_unsupported_target_does_not_reuse_margin_terms(tmp_path):
    path = tmp_path / "rows.jsonl"
    first = asset("X", -0.05, okx_cross_mmr=0.01, okx_cross_tier_max_size=100.0)
    second = asset("X", -0.05, okx_cross_tier_error="target quantity exceeds the highest published OKX margin tier")
    write_rows(path, [
        ("2026-01-01T00:00:00+00:00", [first]),
        ("2026-01-01T01:00:00+00:00", [second]),
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["okx_cross_mmr"] is None
    assert row["okx_cross_tier_max_size"] is None
    assert "exceeds the highest" in row["okx_cross_tier_error"]


def test_latest_basis_matches_newest_market_snapshot(tmp_path):
    path = tmp_path / "rows.jsonl"
    funded = asset("X", -0.05, cross_basis_bps=-10.0)
    stale = asset("X", None, cross_basis_bps=7.0)
    write_rows(path, [
        ("2026-01-01T00:00:00+00:00", [funded]),
        ("2026-01-01T01:00:00+00:00", [stale]),
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["latest_basis_bps"] == 7.0
    assert row["selected_convergence_total_cost_bps"] == row["selected_roundtrip_cost_bps"]


def test_transient_basis_cost_uses_persistent_mean_not_zero(tmp_path):
    path = tmp_path / "rows.jsonl"
    bases = [-12.0, -8.0] * 5 + [-12.0]
    write_rows(path, [
        (f"2026-01-01T{hour:02d}:00:00+00:00", [asset("X", -0.05, cross_basis_bps=basis)])
        for hour, basis in enumerate(bases)
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["direction"] == "long_okx_short_hl"
    assert row["latest_basis_bps"] == -12.0
    # Perfect sign alternation is oscillatory rather than exponentially
    # decaying, so no positive-half-life estimate should be reported.
    assert row["basis_half_life_steps"] is None
    assert row["selected_transient_basis_cost_bps"] > 0.0


def test_flat_basis_history_has_no_identifiable_half_life(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [
        (f"2026-01-01T{hour:02d}:00:00+00:00", [asset("X", -0.05, cross_basis_bps=-10.0)])
        for hour in range(12)
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["basis_level_reversion_coef"] is None
    assert row["basis_half_life_steps"] is None


def test_positive_ar1_basis_reports_half_life(tmp_path):
    path = tmp_path / "rows.jsonl"
    bases = [-10.0 + 8.0 * (0.5 ** step) for step in range(12)]
    write_rows(path, [
        (f"2026-01-01T{hour:02d}:00:00+00:00", [asset("X", -0.05, cross_basis_bps=basis)])
        for hour, basis in enumerate(bases)
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["basis_half_life_steps"] == pytest.approx(1.0)


def test_smoothed_basis_rejects_observations_separated_by_recording_gap(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [
        ("2026-01-01T00:00:00+00:00", [asset("X", -0.05, cross_basis_bps=-20.0)]),
        ("2026-01-01T00:05:00+00:00", [asset("X", -0.05, cross_basis_bps=-20.0)]),
        ("2026-01-01T01:30:00+00:00", [asset("X", -0.05, cross_basis_bps=-5.0)]),
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["median3_basis_bps"] == -20.0
    assert row["smooth3_basis_bps"] is None


def test_smoothed_basis_history_does_not_cross_large_recording_gap(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = []
    start = pd.Timestamp("2026-01-01T00:00:00+00:00")
    # A long pre-gap history that would produce a valid baseline if it were
    # incorrectly carried forward, then a fresh three-print post-gap segment.
    for minute in range(0, 360, 5):
        ts = start + pd.Timedelta(minutes=minute)
        rows.append((str(ts), [asset("X", -0.05, cross_basis_bps=-12.0)]))
    resume = start + pd.Timedelta(hours=12)
    for minute in range(0, 15, 5):
        ts = resume + pd.Timedelta(minutes=minute)
        rows.append((str(ts), [asset("X", -0.05, cross_basis_bps=-8.0)]))
    write_rows(path, rows)
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["smooth3_basis_bps"] == -8.0
    assert row["smooth3_basis_window_mean_bps"] is None
    assert row["smooth3_basis_window_std_bps"] is None


def test_smoothed_basis_tolerates_normal_recorder_jitter(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [
        ("2026-01-01T00:04:59+00:00", [asset("X", -0.05, cross_basis_bps=-12.0)]),
        ("2026-01-01T00:09:01+00:00", [asset("X", -0.05, cross_basis_bps=-11.0)]),
        ("2026-01-01T00:14:59+00:00", [asset("X", -0.05, cross_basis_bps=-10.0)]),
    ])
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["smooth3_basis_bps"] == -11.0


def test_analysis_preserves_snapshot_target_notional_provenance(tmp_path):
    path = tmp_path / "rows.jsonl"
    payload = {"ts": "2026-01-01T00:00:00+00:00", "target_notional": 5000.0, "assets": [asset("X", -0.05)]}
    path.write_text(json.dumps(payload) + "\n")
    assert analyze_crossvenue_snapshots(path)["target_notional"] == 5000.0


def test_analysis_flags_mixed_symbol_target_notional(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"ts": "2026-01-01T00:00:00+00:00", "target_notional": 5000.0, "assets": [asset("X", -0.05)]},
        {"ts": "2026-01-01T00:00:00+00:00", "target_notional": 10000.0, "assets": [asset("Y", -0.05)]},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = analyze_crossvenue_snapshots(path)
    assert out["target_notional"] is None
    assert out["target_notional_mismatch"] == {"X": 5000.0, "Y": 10000.0}


def test_growth_mode_uses_latest_book_even_when_funding_row_is_older(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"ts": "2026-01-01T00:00:00+00:00", "target_notional": 10000.0, "assets": [{**asset("X", -0.05), "hl_growth_mode": "disabled"}]},
        {"ts": "2026-01-01T00:05:00+00:00", "target_notional": 10000.0, "assets": [{k: v for k, v in asset("X", -0.05).items() if k != "okx_hl_instant_spread_ann"} | {"hl_growth_mode": "enabled"}]},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    row = analyze_crossvenue_snapshots(path)["symbols"][0]
    assert row["hl_growth_mode"] == "enabled"
    assert row["taker_fee_roundtrip_bps"] == 11.8
