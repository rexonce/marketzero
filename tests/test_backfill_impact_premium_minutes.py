from scripts.backfill_impact_premium_minutes import causal_leverage_imn


def snapshot(captured, update, imn=5000.0):
    return {
        "event_type": "binance_leverage_bracket_snapshot_v0_1",
        "captured_ms": captured,
        "sha256": "abc",
        "symbols": {"SOXLUSDT": {"imn_usd": imn, "bracket_update_ms": update}},
    }


def test_causal_imn_accepts_retrospective_snapshot_when_bracket_predates_minute():
    proof = causal_leverage_imn("SOXLUSDT", 2_000, [snapshot(3_000, 1_000)])
    assert proof is not None
    assert proof["imn_usd"] == 5000.0
    assert proof["snapshot_captured_ms"] == 3_000


def test_causal_imn_rejects_future_snapshot_when_bracket_updated_after_minute():
    assert causal_leverage_imn("SOXLUSDT", 2_000, [snapshot(3_000, 2_500)]) is None


def test_causal_imn_accepts_already_captured_snapshot():
    proof = causal_leverage_imn("SOXLUSDT", 2_000, [snapshot(1_500, 1_000)])
    assert proof is not None
    assert proof["snapshot_captured_ms"] == 1_500
