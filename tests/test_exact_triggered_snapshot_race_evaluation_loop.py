from scripts.exact_triggered_snapshot_race_evaluation_loop import evaluation_complete, pending_entries


def entry(key="a", status="frozen_entry", snapshot="2026-12-17T01:00:00Z"):
    return {
        "freeze_type": "bstock_snapshot_race_entry_v1",
        "status": status,
        "symbol": "SQQQ",
        "snapshot_utc": snapshot,
        "entry_freeze_sha256": key,
    }


def test_pending_entries_waits_for_final_exit_plus_buffer():
    rows = [entry()]
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms
    snapshot_ms = parse_ms("2026-12-17T01:00:00Z")
    assert pending_entries(rows, [], snapshot_ms + 119_000) == []
    assert len(pending_entries(rows, [], snapshot_ms + 130_000)) == 1


def test_pending_entries_deduplicates_and_skips_completed():
    rows = [entry("a"), entry("a"), entry("b")]
    evals = [{
        "status": "evaluated",
        "entry_freeze_sha256": "a",
        "arms": [{"status": "evaluated"}],
    }]
    from scripts.freeze_bstock_snapshot_race_entry import parse_ms
    pending = pending_entries(rows, evals, parse_ms("2026-12-17T01:00:00Z") + 130_000)
    assert [row["entry_freeze_sha256"] for row in pending] == ["b"]


def test_incomplete_evaluation_does_not_mark_entry_complete():
    row = {"status": "evaluated", "arms": [{"status": "evaluated"}, {"status": "not_yet_reached"}]}
    assert evaluation_complete(row) is False


def test_evaluate_entry_passes_absolute_paths(monkeypatch, tmp_path):
    import scripts.exact_triggered_snapshot_race_evaluation_loop as loop

    commands = []

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        return Result()

    monkeypatch.setattr(loop.subprocess, "run", fake_run)
    row = {"symbol": "SQQQ", "entry_freeze_sha256": "abc"}
    rel = tmp_path / "relative.jsonl"
    loop.evaluate_entry(tmp_path, row, rel, rel, rel, rel)
    assert all(str(tmp_path) in part for part in commands[0] if part.endswith("relative.jsonl"))


def test_normalize_cli_paths_collapses_missing_parent_dotdot(tmp_path):
    import argparse
    import scripts.exact_triggered_snapshot_race_evaluation_loop as loop

    weird = tmp_path / "missing" / ".." / "evaluations.jsonl"
    args = argparse.Namespace(entries=weird, evaluations=weird, spot_race_dir=weird, futures_depth_dir=weird)
    out = loop.normalize_cli_paths(args)
    expected = (tmp_path / "evaluations.jsonl").resolve()
    assert out.evaluations == expected
    assert out.entries == out.evaluations == out.spot_race_dir == out.futures_depth_dir
