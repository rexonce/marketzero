import json

from scripts.backfill_impact_premium_minutes import build_minute_rows, invalidation_rows, leverage_imn_evidence, needs_append


def snapshot(captured, update, imn=5000.0):
    return {
        "event_type": "binance_leverage_bracket_snapshot_v0_1",
        "captured_ms": captured,
        "sha256": "abc",
        "symbols": {"SOXLUSDT": {"imn_usd": imn, "bracket_update_ms": update}},
    }


def test_imn_labels_retrospective_snapshot_as_noncausal_missing_past_proof():
    proof = leverage_imn_evidence("SOXLUSDT", 2_000, [snapshot(3_000, 1_000)])
    assert proof is not None
    assert proof["imn_usd"] == 5000.0
    assert proof["snapshot_captured_ms"] == 3_000
    assert proof["evidence_class"] == "retrospective_unchanged_proof"
    assert proof["strict_point_in_time_causal"] is False


def test_imn_rejects_future_snapshot_when_bracket_updated_after_minute():
    assert leverage_imn_evidence("SOXLUSDT", 2_000, [snapshot(3_000, 2_500)]) is None


def test_imn_accepts_already_captured_snapshot_as_strict_point_in_time():
    proof = leverage_imn_evidence("SOXLUSDT", 2_000, [snapshot(1_500, 1_000)])
    assert proof is not None
    assert proof["snapshot_captured_ms"] == 1_500
    assert proof["evidence_class"] == "point_in_time_capture"
    assert proof["strict_point_in_time_causal"] is True


def test_later_effective_bracket_disqualifies_stale_point_in_time_capture():
    strict = snapshot(1_500, 1_000, imn=5000.0)
    retro = snapshot(3_000, 1_800, imn=7000.0)
    proof = leverage_imn_evidence("SOXLUSDT", 2_000, [strict, retro])
    assert proof is not None
    assert proof["imn_usd"] == 7000.0
    assert proof["evidence_class"] == "retrospective_unchanged_proof"
    assert proof["strict_point_in_time_causal"] is False
    assert proof["stale_point_in_time_capture_disqualified"] is True


def test_matching_later_bracket_does_not_disqualify_strict_capture():
    strict = snapshot(1_500, 1_000, imn=5000.0)
    retro = snapshot(3_000, 1_000, imn=5000.0)
    proof = leverage_imn_evidence("SOXLUSDT", 2_000, [strict, retro])
    assert proof["evidence_class"] == "point_in_time_capture"
    assert proof["strict_point_in_time_causal"] is True


def test_undated_later_snapshot_cannot_disqualify_strict_capture():
    strict = snapshot(1_500, 1_000, imn=5000.0)
    undated = snapshot(3_000, 0, imn=7000.0)
    proof = leverage_imn_evidence("SOXLUSDT", 2_000, [strict, undated])
    assert proof["imn_usd"] == 5000.0
    assert proof["evidence_class"] == "point_in_time_capture"
    assert proof["strict_point_in_time_causal"] is True


def test_midminute_leverage_change_uses_sample_time_notional(tmp_path):
    depth = tmp_path / "depth.jsonl"
    rows = []
    for recv_unix in (1.0, 2.0):
        rows.append({
            "event": "depthUpdate",
            "symbol": "SOXLUSDT",
            "recv_unix": recv_unix,
            "data": {
                "b": [[99.0, 51.0], [98.0, 100.0]],
                "a": [[101.0, 51.0], [102.0, 100.0]],
            },
        })
    depth.write_text("".join(json.dumps(row) + "\n" for row in rows))
    snapshots = [snapshot(500, 100, imn=5000.0), snapshot(3_000, 1_500, imn=7000.0)]
    out, _summary = build_minute_rows(
        [depth],
        {"SOXLUSDT": [(900, 98.5), (1_900, 98.5)]},
        {"SOXLUSDT"},
        70_000,
        snapshots,
    )
    assert len(out) == 1
    row = out[0]
    assert row["sample_count"] == 2
    assert row["imn_usd"] is None
    assert {item["imn_usd"] for item in row["imn_provenance"]} == {5000.0, 7000.0}
    first_bid = 99.0
    second_bid = 7000.0 / (51.0 + ((7000.0 - 99.0 * 51.0) / 98.0))
    assert abs(row["mean_impact_bid"] - ((first_bid + second_bid) / 2.0)) < 1e-9
    assert row["backfill_algorithm_version"] == "impact_premium_sample_imn_v0_6"


def test_needs_append_accepts_corrected_signature_once():
    old = {
        "symbol": "SOXLUSDT",
        "minute_ms": 0,
        "backfill_complete_minute": True,
        "imn_provenance": [{"imn_usd": 5000.0}],
        "premium": 0.1,
        "sample_count": 2,
        "incomplete_count": 0,
        "mean_impact_bid": 99.0,
        "mean_impact_ask": 101.0,
        "mean_index": 100.0,
        "imn_usd": 5000.0,
        "imn_strict_point_in_time_causal": True,
        "epistemic_mode": "missing_past_reconstruction",
    }
    corrected = dict(old, premium=0.2, backfill_algorithm_version="impact_premium_sample_imn_v0_6")
    existing = {("SOXLUSDT", 0): old}
    assert needs_append(corrected, existing) is True
    existing = {("SOXLUSDT", 0): corrected}
    assert needs_append(corrected, existing) is False


def test_invalidation_rows_mark_previously_supported_minutes_without_depth_gaps():
    old = {"symbol": "SOXLUSDT", "minute_ms": 60_000, "written_ms": 10_000, "backfill_complete_minute": True, "backfill_source": "test_backfill"}
    existing = {("SOXLUSDT", 60_000): old, ("SOXLUSDT", 120_000): dict(old, minute_ms=120_000)}
    rows = [{"symbol": "SOXLUSDT", "minute_ms": 120_000}]
    out = invalidation_rows(existing, rows, [["SOXLUSDT", 60_000], ["SOXLUSDT", 120_000]], 20_000)
    assert len(out) == 1
    assert out[0]["minute_ms"] == 60_000
    assert out[0]["reconstruction_invalidated"] is True
    assert out[0]["invalidates_written_ms"] == 10_000
    assert out[0]["backfill_complete_minute"] is False


def test_invalidation_rows_do_not_invalidate_live_recorded_minutes():
    live = {"symbol": "SOXLUSDT", "minute_ms": 60_000, "written_ms": 10_000, "premium": 0.001}
    assert invalidation_rows({("SOXLUSDT", 60_000): live}, [], [["SOXLUSDT", 60_000]], 20_000) == []


def test_compare_existing_ignores_invalidations_when_correction_returns(tmp_path):
    import json

    from scripts.backfill_impact_premium_minutes import compare_existing

    path = tmp_path / "minutes.jsonl"
    path.write_text(json.dumps({
        "event_type": "impact_premium_minute_v0_5", "symbol": "SOXLUSDT", "minute_ms": 60_000,
        "sample_count": 0, "reconstruction_invalidated": True, "written_ms": 10_000,
    }) + "\n")
    correction = {"symbol": "SOXLUSDT", "minute_ms": 60_000, "premium": 0.001}
    assert compare_existing([correction], path)["overlap_count"] == 0
