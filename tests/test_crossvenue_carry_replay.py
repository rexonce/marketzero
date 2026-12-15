import json

import pandas as pd
import pytest

from scripts.replay_crossvenue_carry_shadow import load_okx_funding, replay_decision


def write_frame(tmp_path):
    times = pd.date_range("2026-12-16 00:00", periods=12, freq="h", tz="UTC")
    rows = []
    for ts in times:
        rows.append({"ts": str(ts), "assets": [{"symbol": "MUUSDT", "okx_mid": 100.0, "hl_mid": 100.0, "cross_basis_bps": 0.0}]})
    path = tmp_path / "snapshots.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def write_funding(root, okx_rate=0.001, hl_rate=0.0001):
    (root / "okx_equity_commodity_funding_full").mkdir(parents=True)
    (root / "hyperliquid_funding").mkdir(parents=True)
    okx_times = pd.date_range("2026-12-16 08:00", periods=1, freq="8h", tz="UTC")
    pd.DataFrame({"calc_time": okx_times.strftime("%Y-%m-%d %H:%M:%S"), "last_funding_rate": okx_rate}).to_csv(
        root / "okx_equity_commodity_funding_full" / "muusdt_funding.csv", index=False
    )
    hl_times = pd.date_range("2026-12-16 01:00", periods=11, freq="h", tz="UTC")
    pd.DataFrame({"time": hl_times.strftime("%Y-%m-%d %H:%M:%S"), "funding_rate": hl_rate}).to_csv(
        root / "hyperliquid_funding" / "xyz_mu_funding.csv", index=False
    )


def test_replay_exact_funding_signs_and_fixed_unit_price():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_frame(root)
        write_funding(root)
        decision = {"decision_boundary": "2026-12-16T00:00:00", "positions": {"MU": {"weight": 0.25, "direction": "long_okx_short_hl"}}}
        # Build a snapshots dataframe through the file loader path semantics.
        from scripts.replay_crossvenue_carry_shadow import load_snapshots

        result = replay_decision(decision, load_snapshots(root / "snapshots.jsonl"), root, pd.Timestamp("2026-12-16 11:00", tz="UTC"))
        row = result["positions"][0]
        assert row["complete"] is True
        assert row["price_cash"] == 0.0
        # q=0.0025 units. Long OKX pays 0.001 at 08:00; short HL receives
        # 0.0001 at each of 01:00 through 11:00 inclusive.
        assert row["funding_cash"] == pytest.approx(-0.0025 * 100.0 * 0.001 + 11 * 0.0025 * 100.0 * 0.0001)
        assert result["portfolio"]["complete"] is True


def test_missing_funding_makes_replay_incomplete():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_frame(root)
        decision = {"decision_boundary": "2026-12-16T00:00:00", "positions": {"MU": {"weight": 0.25, "direction": "long_okx_short_hl"}}}
        from scripts.replay_crossvenue_carry_shadow import load_snapshots

        result = replay_decision(decision, load_snapshots(root / "snapshots.jsonl"), root, pd.Timestamp("2026-12-16 01:30", tz="UTC"))
        assert result["positions"][0]["complete"] is False
        assert result["portfolio"]["complete"] is False



def decision_row():
    return {"decision_boundary": "2026-12-16T00:00:00", "positions": {"MU": {"weight": 0.25, "direction": "long_okx_short_hl"}}}


def test_cutoff_before_entry_rejects_position_and_marks_incomplete(tmp_path):
    write_frame(tmp_path)
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(
        decision_row(), load_snapshots(tmp_path / "snapshots.jsonl"), tmp_path,
        pd.Timestamp("2026-12-15 23:00", tz="UTC"),
    )
    assert result["positions"][0]["error"] == "entry after replay cutoff"
    assert result["portfolio"]["complete"] is False
    assert result["portfolio"]["position_errors"]


def test_no_causal_entry_marks_portfolio_incomplete(tmp_path):
    write_frame(tmp_path)
    decision = decision_row()
    decision["decision_boundary"] = "2026-12-15T22:00:00"
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(decision, load_snapshots(tmp_path / "snapshots.jsonl"), tmp_path)
    assert result["positions"][0]["error"] == "no causal entry snapshot"
    assert result["portfolio"]["complete"] is False


def test_missing_mid_rejects_position_instead_of_nan(tmp_path):
    write_frame(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "snapshots.jsonl").read_text().splitlines()]
    rows[0]["assets"][0]["okx_mid"] = None
    (tmp_path / "snapshots.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(decision_row(), load_snapshots(tmp_path / "snapshots.jsonl"), tmp_path)
    assert "invalid entry/exit prices" in result["positions"][0]["error"]
    assert result["portfolio"]["complete"] is False


def test_okx_funding_default_download_directory_is_used(tmp_path):
    (tmp_path / "okx_funding").mkdir()
    pd.DataFrame({"calc_time": ["2026-12-16 08:00:00"], "last_funding_rate": [0.001]}).to_csv(
        tmp_path / "okx_funding" / "muusdt_funding.csv", index=False
    )
    frame = load_okx_funding(tmp_path, "MUUSDT")
    assert len(frame) == 1
    assert frame.iloc[0]["funding_rate"] == 0.001


def test_output_cannot_overwrite_funding_history(tmp_path, monkeypatch):
    write_frame(tmp_path)
    write_funding(tmp_path)
    decisions = tmp_path / "decisions.jsonl"
    row = decision_row()
    row["experiment"] = "okx_hyperliquid_crossvenue_structural_funding_carry_shadow"
    decisions.write_text(json.dumps(row) + "\n")
    funding_path = tmp_path / "okx_equity_commodity_funding_full" / "muusdt_funding.csv"
    original = funding_path.read_bytes()
    import scripts.replay_crossvenue_carry_shadow as replay

    monkeypatch.setattr(
        "sys.argv",
        [
            "replay",
            "--decisions", str(decisions),
            "--snapshots", str(tmp_path / "snapshots.jsonl"),
            "--artifact-root", str(tmp_path),
            "--out", str(funding_path),
        ],
    )
    with pytest.raises(ValueError, match="must not overwrite"):
        replay.main()
    assert funding_path.read_bytes() == original


def test_embedded_hyperliquid_funding_supplements_csv(tmp_path):
    write_frame(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "snapshots.jsonl").read_text().splitlines()]
    for i, row in enumerate(rows):
        settlement = pd.Timestamp("2026-12-16 01:00", tz="UTC") + pd.Timedelta(hours=i)
        row["assets"][0]["hl_last_settled_funding_1h"] = 0.0002
        row["assets"][0]["hl_last_funding_time_ms"] = int(settlement.timestamp() * 1000)
    (tmp_path / "snapshots.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    from scripts.replay_crossvenue_carry_shadow import load_embedded_hl_funding, load_snapshots

    frame = load_snapshots(tmp_path / "snapshots.jsonl")
    embedded = load_embedded_hl_funding(frame)
    assert len(embedded) == 12
    assert embedded["funding_rate"].iloc[0] == pytest.approx(0.0002)


def test_embedded_okx_funding_infers_settlement_from_clock_transition():
    from scripts.replay_crossvenue_carry_shadow import load_embedded_okx_funding
    frame = pd.DataFrame([
        {"ts": pd.Timestamp("2026-12-16 07:59", tz="UTC"), "okx_funding_time_ms": 1797379200000, "okx_settled_funding_8h": 0.001, "okx_settlement_state": "settled"},
        {"ts": pd.Timestamp("2026-12-16 08:01", tz="UTC"), "okx_funding_time_ms": 1797408000000, "okx_settled_funding_8h": None, "okx_settlement_state": "processing"},
        {"ts": pd.Timestamp("2026-12-16 08:06", tz="UTC"), "okx_funding_time_ms": 1797408000000, "okx_settled_funding_8h": 0.002, "okx_settlement_state": "settled"},
    ])
    out = load_embedded_okx_funding(frame)
    assert len(out) == 1
    assert out.iloc[0]["time"] == pd.Timestamp(1797379200000, unit="ms", tz="UTC")
    assert out.iloc[0]["funding_rate"] == pytest.approx(0.002)


def test_embedded_okx_funding_rejects_multi_settlement_gap():
    from scripts.replay_crossvenue_carry_shadow import load_embedded_okx_funding
    frame = pd.DataFrame([
        {"ts": pd.Timestamp("2026-12-16 07:59", tz="UTC"), "okx_funding_time_ms": 1_000_000, "okx_settled_funding_8h": 0.001, "okx_settlement_state": "settled"},
        {"ts": pd.Timestamp("2026-12-17 00:01", tz="UTC"), "okx_funding_time_ms": 1_000_000 + 16 * 3_600_000, "okx_settled_funding_8h": 0.002, "okx_settlement_state": "settled"},
    ])
    assert load_embedded_okx_funding(frame).empty


def test_official_okx_history_wins_over_inferred_snapshot_rate(tmp_path):
    write_frame(tmp_path)
    write_funding(tmp_path, okx_rate=0.001)
    rows = [json.loads(line) for line in (tmp_path / "snapshots.jsonl").read_text().splitlines()]
    rows[7]["assets"][0]["okx_funding_time_ms"] = int(pd.Timestamp("2026-12-16 08:00", tz="UTC").timestamp() * 1000)
    rows[8]["assets"][0]["okx_funding_time_ms"] = int(pd.Timestamp("2026-12-16 16:00", tz="UTC").timestamp() * 1000)
    rows[8]["assets"][0]["okx_settled_funding_8h"] = 0.009
    rows[8]["assets"][0]["okx_settlement_state"] = "settled"
    (tmp_path / "snapshots.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(decision_row(), load_snapshots(tmp_path / "snapshots.jsonl"), tmp_path, pd.Timestamp("2026-12-16 11:00", tz="UTC"))
    okx_event = next(row for row in result["positions"][0]["funding_events"] if row["venue"] == "okx")
    assert okx_event["rate"] == pytest.approx(0.001)


def test_rejected_position_makes_cost_subtotal_incomplete(tmp_path):
    write_frame(tmp_path)
    decision = decision_row()
    decision["selection_meta"] = {"diagnostics": [{"symbol": "MU", "visible_roundtrip_cost_bps": 2.0}]}
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(
        decision, load_snapshots(tmp_path / "snapshots.jsonl"), tmp_path,
        pd.Timestamp("2026-12-15 23:00", tz="UTC"),
    )
    assert result["portfolio"]["position_errors"]
    assert result["portfolio"]["cost_missing_symbols"] == []
    assert result["portfolio"]["cost_complete"] is False


def test_frozen_funding_spread_exit_uses_confirmations_and_delay(tmp_path):
    times = pd.date_range("2026-12-16 00:00", periods=8, freq="5min", tz="UTC")
    spreads = [-0.05, -0.05, 0.01, -0.05, 0.01, 0.01, 0.01, 0.01]
    rows = []
    for i, ts in enumerate(times):
        rows.append({"ts": str(ts), "assets": [{"symbol": "MUUSDT", "okx_mid": 100.0 + i, "hl_mid": 100.0, "okx_hl_instant_spread_ann": spreads[i]}]})
    path = tmp_path / "snapshots.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    decision = decision_row()
    decision["exit_policy"] = {"type": "instant_funding_spread_sign", "exit_spread_threshold_ann": 0.0, "confirmations": 2, "execution_delay_snapshots": 1}
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(decision, load_snapshots(path), tmp_path, pd.Timestamp("2026-12-16 00:40", tz="UTC"))
    row = result["positions"][0]
    assert row["exit_policy"]["triggered"] is True
    assert row["exit_policy"]["trigger_ts"] == str(pd.Timestamp("2026-12-16 00:25", tz="UTC"))
    assert row["end_ts"] == str(pd.Timestamp("2026-12-16 00:30", tz="UTC"))
    assert row["final_okx_mid"] == pytest.approx(106.0)


def test_without_frozen_exit_policy_positions_remain_static(tmp_path):
    write_frame(tmp_path)
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(decision_row(), load_snapshots(tmp_path / "snapshots.jsonl"), tmp_path, pd.Timestamp("2026-12-16 11:00", tz="UTC"))
    assert result["positions"][0]["exit_policy"]["applied"] is False


def test_funding_spread_exit_skips_unpriced_snapshot_for_later_priced_row(tmp_path):
    times = pd.date_range("2026-12-16 00:00", periods=8, freq="5min", tz="UTC")
    rows = []
    for i, ts in enumerate(times):
        rows.append({"ts": str(ts), "assets": [{"symbol": "MUUSDT", "okx_mid": 100.0 + i, "hl_mid": 100.0, "okx_hl_instant_spread_ann": 0.01}]})
    rows[3]["assets"][0]["hl_mid"] = None
    path = tmp_path / "snapshots.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    decision = decision_row()
    decision["exit_policy"] = {"type": "instant_funding_spread_sign", "exit_spread_threshold_ann": 0.0, "confirmations": 2, "execution_delay_snapshots": 1}
    from scripts.replay_crossvenue_carry_shadow import load_snapshots

    result = replay_decision(decision, load_snapshots(path), tmp_path, pd.Timestamp("2026-12-16 00:40", tz="UTC"))
    row = result["positions"][0]
    assert row["exit_policy"]["triggered"] is True
    assert row["end_ts"] == str(pd.Timestamp("2026-12-16 00:20", tz="UTC"))
    assert row["final_okx_mid"] == pytest.approx(104.0)


def test_hyperliquid_funding_history_accepts_mixed_timestamp_precision(tmp_path):
    (tmp_path / "hyperliquid_funding").mkdir()
    pd.DataFrame({
        "time": ["2026-12-16 01:00:00.000", "2026-12-16 02:00:00"],
        "funding_rate": [0.0001, 0.0002],
    }).to_csv(tmp_path / "hyperliquid_funding" / "xyz_mu_funding.csv", index=False)
    from scripts.replay_crossvenue_carry_shadow import load_hl_funding

    frame = load_hl_funding(tmp_path, "MU")
    assert len(frame) == 2
    assert frame.iloc[-1]["funding_rate"] == pytest.approx(0.0002)
