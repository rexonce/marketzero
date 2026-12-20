import json

from scripts.record_binance_leverage_brackets import append_snapshot


def row(captured, leverage=20.0):
    return {
        "event_type": "binance_leverage_bracket_snapshot_v0_1",
        "captured_ms": captured,
        "captured_utc": "test",
        "symbols": {"SOXLUSDT": {"max_open_pos_leverage": leverage, "imn_usd": leverage * 200, "bracket_update_ms": 1}},
        "missing_symbols": [],
        "sha256": str(captured),
    }


def test_snapshots_append_unchanged_observations_by_default(tmp_path):
    path = tmp_path / "snapshots.jsonl"
    assert append_snapshot(path, row(1_000))
    assert append_snapshot(path, row(2_000))
    assert len(path.read_text().splitlines()) == 2


def test_snapshots_can_dedupe_unchanged_rows_explicitly(tmp_path):
    path = tmp_path / "snapshots.jsonl"
    assert append_snapshot(path, row(1_000), dedupe_unchanged=True)
    assert not append_snapshot(path, row(2_000), dedupe_unchanged=True)
    assert append_snapshot(path, row(3_000, leverage=25.0), dedupe_unchanged=True)
    assert len(path.read_text().splitlines()) == 2
