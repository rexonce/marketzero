import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.freeze_crossvenue_carry_shadow import freeze_decision, select_crossvenue_shadow


def asset(symbol, spread, cost=1.0):
    return {
        "symbol": symbol,
        "okx_hl_instant_spread_ann": spread,
        "cross_basis_bps": -10.0,
        "okx_buy_cost_bps": cost,
        "okx_sell_cost_bps": cost,
        "hl_buy_cost_bps": cost,
        "hl_sell_cost_bps": cost,
        "okx_buy_complete": True,
        "okx_sell_complete": True,
        "hl_buy_complete": True,
        "hl_sell_complete": True,
        "okx_settlement_state": "settled",
    }


def write_snapshots(path):
    with open(path, "w", encoding="utf-8") as handle:
        for hour in range(3):
            handle.write(json.dumps({
                "ts": f"2026-01-01T0{hour}:00:00+00:00",
                "assets": [asset("MUUSDT", -0.055), asset("NVDAUSDT", 0.01)],
            }) + "\n")


def test_select_crossvenue_shadow_requires_stability_cost_and_eligibility(tmp_path):
    path = tmp_path / "snapshots.jsonl"
    write_snapshots(path)
    from scripts.analyze_crossvenue_forward_snapshots import analyze_crossvenue_snapshots
    analysis = analyze_crossvenue_snapshots(path)
    positions, selected, meta = select_crossvenue_shadow(analysis)
    assert list(positions) == ["MU"]
    assert positions["MU"]["direction"] == "long_okx_short_hl"
    assert positions["MU"]["weight"] == 0.25
    assert meta["cash_weight"] == 0.75
    nvda = next(row for row in meta["diagnostics"] if row["symbol"] == "NVDA")
    assert "mean funding spread below threshold" in nvda["exclusion_reasons"]


def test_freeze_decision_is_append_only_per_boundary(tmp_path):
    snapshots = tmp_path / "snapshots.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    write_snapshots(snapshots)
    created = pd.Timestamp("2026-01-01 12:00")
    boundary = pd.Timestamp("2026-01-01 16:00")
    record = freeze_decision(snapshots, decisions, boundary=boundary, created=created)
    assert record["research_only"] is True
    assert decisions.exists()
    with pytest.raises(ValueError, match="immutable decision"):
        freeze_decision(snapshots, decisions, boundary=boundary, created=created)
    assert len(decisions.read_text().strip().splitlines()) == 1


def test_freeze_decision_ignores_snapshots_after_creation(tmp_path):
    snapshots = tmp_path / "snapshots.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    write_snapshots(snapshots)
    with open(snapshots, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": "2026-01-01T12:30:00+00:00", "assets": [asset("AMDUSDT", -0.10)]}) + "\n")
    created = pd.Timestamp("2026-01-01 12:00")
    record = freeze_decision(snapshots, decisions, boundary=pd.Timestamp("2026-01-01 16:00"), created=created)
    assert "AMD" not in record["positions"]
    assert record["selection_data_window"]["end_utc"] < "2026-01-01 12:00:00"


def test_offset_boundary_is_canonicalized_to_utc(tmp_path):
    snapshots = tmp_path / "snapshots.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    write_snapshots(snapshots)
    created = pd.Timestamp("2026-01-01 12:00")
    first = freeze_decision(snapshots, decisions, boundary=pd.Timestamp("2026-01-01T18:00:00+02:00"), created=created)
    assert first["decision_boundary"] == "2026-01-01T16:00:00"
    with pytest.raises(ValueError, match="immutable decision"):
        freeze_decision(snapshots, decisions, boundary=pd.Timestamp("2026-01-01T16:00:00"), created=created)


def test_missing_fresh_spread_and_incomplete_newest_book_block_selection(tmp_path):
    path = tmp_path / "snapshots.jsonl"
    write_snapshots(path)
    stale = asset("MUUSDT", None)
    stale["hl_buy_complete"] = False
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": "2026-01-01T03:00:00+00:00", "assets": [stale]}) + "\n")
    from scripts.analyze_crossvenue_forward_snapshots import analyze_crossvenue_snapshots
    analysis = analyze_crossvenue_snapshots(path)
    row = next(item for item in analysis["symbols"] if item["symbol"] == "MUUSDT")
    assert row["fresh_spread"] is False
    assert row["visible_book_complete"] is False
    positions, _, meta = select_crossvenue_shadow(analysis)
    assert "MU" not in positions
    diagnostic = next(item for item in meta["diagnostics"] if item["symbol"] == "MU")
    assert "stale funding spread" in diagnostic["exclusion_reasons"]


def test_magnitude_weighted_mean_must_agree_with_latest_direction(tmp_path):
    path = tmp_path / "snapshots.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        spreads = [0.95] + [-0.05] * 9
        for hour, spread in enumerate(spreads):
            handle.write(json.dumps({"ts": f"2026-01-01T{hour:02d}:00:00+00:00", "assets": [asset("MUUSDT", spread)]}) + "\n")
    from scripts.analyze_crossvenue_forward_snapshots import analyze_crossvenue_snapshots
    analysis = analyze_crossvenue_snapshots(path)
    row = next(item for item in analysis["symbols"] if item["symbol"] == "MUUSDT")
    assert row["mean_spread_ann"] > 0.0
    assert row["latest_spread_ann"] < 0.0
    positions, _, meta = select_crossvenue_shadow(analysis)
    assert "MU" not in positions
    diagnostic = next(item for item in meta["diagnostics"] if item["symbol"] == "MU")
    assert "mean and latest funding spread signs disagree" in diagnostic["exclusion_reasons"]


def test_cli_boundary_matching_is_timezone_equivalent(tmp_path):
    import subprocess
    import sys

    decisions = tmp_path / "decisions.jsonl"
    decision = {
        "experiment": "okx_hyperliquid_crossvenue_structural_funding_carry_shadow",
        "decision_boundary": "2026-12-15T20:00:00",
        "positions": {},
        "cash_weight": 1.0,
    }
    decisions.write_text(pd.Series([json.dumps(decision)]).str.cat(sep="\n") + "\n")
    snapshots = tmp_path / "snapshots.jsonl"
    snapshots.write_text(json.dumps({"ts": "2026-12-15T20:01:00+00:00", "assets": []}) + "\n")
    out = tmp_path / "out.json"
    result = subprocess.run([
        sys.executable, "scripts/replay_crossvenue_carry_shadow.py",
        "--decisions", str(decisions), "--snapshots", str(snapshots),
        "--artifact-root", str(tmp_path), "--decision-boundary", "2026-12-15T20:00:00Z",
        "--end", "2026-12-15T21:00:00Z", "--out", str(out),
    ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text())["decision_boundary"] == "2026-12-15T20:00:00"
