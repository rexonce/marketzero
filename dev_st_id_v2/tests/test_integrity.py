import pytest

from integrity import (
    SchemaViolation,
    compare_action_sequences,
    validate_placebo_pair,
    validate_visible_packet,
)


def valid_packet():
    return {"protocol_context": {"schema_version":"dev-st-id-v2.preregistration/0.3","horizon_steps":12,"actions":["B","S1","S2","S3","D12"],"ordinary_feedback_delay":1,"tie_order":["S1","S2","S3","B","D12"]}, "decision_time": 0, "actions": [], "feedback": [], "audits": [], "remaining_budget": 12}


def test_schema_rejects_hidden_key():
    p = valid_packet()
    p["hidden_best_action"] = "S1"
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p)


def test_schema_accepts_exact_legal_packet():
    validate_visible_packet(valid_packet())


def test_placebo_pair_algebra_passes_exact_fixture():
    ok, details = validate_placebo_pair(
        z_informative=0.8,
        z_placebo=-0.4,
        s_m=1,
        placebo_r=-1,
        shared_eta=True,
        eta_provenance_informative={"stream_id": "test/channel2", "draw_index": 0},
        eta_provenance_placebo={"stream_id": "test/channel2", "draw_index": 0},
        r_provenance={"stream_id": "test/channel3", "draw_index": 0},
    )
    assert ok
    assert details["residual"] <= details["tolerance"]


def test_placebo_pair_rejects_wrong_delta():
    ok, _ = validate_placebo_pair(
        z_informative=0.8,
        z_placebo=0.0,
        s_m=1,
        placebo_r=-1,
        shared_eta=True,
        eta_provenance_informative={"stream_id": "test/channel2", "draw_index": 0},
        eta_provenance_placebo={"stream_id": "test/channel2", "draw_index": 0},
        r_provenance={"stream_id": "test/channel3", "draw_index": 0},
    )
    assert not ok


def test_action_comparator_reports_first_mismatch():
    left = [{"time": 0, "applied_action": "S1"}, {"time": 1, "applied_action": "S1"}]
    right = [{"time": 0, "applied_action": "S1"}, {"time": 1, "applied_action": "S2"}]
    result = compare_action_sequences(left, right)
    assert not result.matched
    assert result.first_mismatch_time == 1
