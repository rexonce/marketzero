from scripts.backfill_impact_premium_minutes import leverage_imn_evidence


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
