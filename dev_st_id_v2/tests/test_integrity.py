import pytest

from integrity import (
    SchemaViolation,
    compare_action_sequences,
    validate_placebo_pair,
    validate_visible_packet,
)


def valid_packet():
    return {
        "protocol_context": {
            "schema_version": "dev-st-id-v2.preregistration/0.3",
            "horizon_steps": 12,
            "actions": ["B", "S1", "S2", "S3", "D12"],
            "ordinary_feedback_delay": 1,
            "tie_order": ["S1", "S2", "S3", "B", "D12"],
        },
        "decision_time": 0,
        "actions": [],
        "feedback": [],
        "audits": [],
        "remaining_budget": 12,
    }


def provenance(stream_suffix, draw_index=0):
    return {"stream_id": f"seed20261221/purpose2/family2/timing1/cell1/replicate0/{stream_suffix}", "draw_index": draw_index}


def valid_pair_kwargs(**overrides):
    expected_eta = provenance("channel2")
    expected_r = provenance("channel3")
    kwargs = {
        "z_informative": 0.8,
        "z_placebo": -0.4,
        "s_m": 1,
        "placebo_r": -1,
        "eta_provenance_informative": dict(expected_eta),
        "eta_provenance_placebo": dict(expected_eta),
        "r_provenance": dict(expected_r),
        "expected_eta_provenance": expected_eta,
        "expected_r_provenance": expected_r,
        "reconstructed_z_informative": 0.8,
        "reconstructed_z_placebo": -0.4,
    }
    kwargs.update(overrides)
    return kwargs


def test_schema_rejects_hidden_key():
    p = valid_packet()
    p["hidden_best_action"] = "S1"
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p)


def test_schema_accepts_exact_legal_packet():
    validate_visible_packet(valid_packet())


def test_schema_rejects_audit_without_corresponding_request():
    p = valid_packet()
    p["decision_time"] = 4
    p["remaining_budget"] = 8
    p["actions"] = [{"time": i, "action": "S1"} for i in range(4)]
    p["feedback"] = [
        {"action_time": i, "action": "S1", "value": 0.1, "arrival_time": i + 1}
        for i in range(1, 4)
    ]
    p["audits"] = [{"request_time": 0, "arrival_time": 3, "z": 0.1}]
    with pytest.raises(SchemaViolation, match="lacks the corresponding D12"):
        validate_visible_packet(p)


def test_schema_accepts_arrived_audit_with_exact_request_delay():
    p = valid_packet()
    p["decision_time"] = 4
    p["remaining_budget"] = 8
    p["actions"] = [{"time": 0, "action": "D12"}, {"time": 1, "action": "S1"}, {"time": 2, "action": "S1"}, {"time": 3, "action": "S1"}]
    p["feedback"] = [
        {"action_time": 1, "action": "S1", "value": 0.1, "arrival_time": 2},
        {"action_time": 2, "action": "S1", "value": 0.1, "arrival_time": 3},
        {"action_time": 3, "action": "S1", "value": 0.1, "arrival_time": 4},
    ]
    p["audits"] = [{"request_time": 0, "arrival_time": 3, "z": 0.1}]
    validate_visible_packet(p, expected_audit_delay=3)


def test_schema_rejects_wrong_audit_delay():
    p = valid_packet()
    p["decision_time"] = 3
    p["remaining_budget"] = 9
    p["actions"] = [{"time": 0, "action": "D12"}, {"time": 1, "action": "S1"}, {"time": 2, "action": "S1"}]
    p["feedback"] = [
        {"action_time": 1, "action": "S1", "value": 0.1, "arrival_time": 2},
        {"action_time": 2, "action": "S1", "value": 0.1, "arrival_time": 3},
    ]
    p["audits"] = [{"request_time": 0, "arrival_time": 2, "z": 0.1}]
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p, expected_audit_delay=3)


def test_schema_rejects_missing_arrived_feedback():
    p = valid_packet()
    p["decision_time"] = 2
    p["remaining_budget"] = 10
    p["actions"] = [{"time": 0, "action": "S1"}, {"time": 1, "action": "S1"}]
    p["feedback"] = []
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p)


def test_schema_rejects_feedback_without_matching_action():
    p = valid_packet()
    p["decision_time"] = 2
    p["remaining_budget"] = 10
    p["actions"] = [{"time": 0, "action": "S1"}, {"time": 1, "action": "S1"}]
    p["feedback"] = [{"action_time": 0, "action": "S2", "value": 0.1, "arrival_time": 1}]
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p)


def test_schema_rejects_due_audit_message_missing():
    p = valid_packet()
    p["decision_time"] = 4
    p["remaining_budget"] = 8
    p["actions"] = [{"time": 0, "action": "D12"}, {"time": 1, "action": "S1"}, {"time": 2, "action": "S1"}, {"time": 3, "action": "S1"}]
    p["feedback"] = [
        {"action_time": 1, "action": "S1", "value": 0.1, "arrival_time": 2},
        {"action_time": 2, "action": "S1", "value": 0.1, "arrival_time": 3},
        {"action_time": 3, "action": "S1", "value": 0.1, "arrival_time": 4},
    ]
    p["audits"] = []
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p, expected_audit_delay=3)


def test_schema_rejects_action_history_gap():
    p = valid_packet()
    p["decision_time"] = 3
    p["remaining_budget"] = 9
    p["actions"] = [{"time": 0, "action": "S1"}, {"time": 2, "action": "S1"}]
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p)


def test_no_audit_row_forbids_d12_and_audit_messages():
    p = valid_packet()
    p["decision_time"] = 1
    p["remaining_budget"] = 11
    p["actions"] = [{"time": 0, "action": "D12"}]
    with pytest.raises(SchemaViolation):
        validate_visible_packet(p, audit_allowed=False)


def test_placebo_pair_algebra_passes_exact_fixture():
    ok, details = validate_placebo_pair(**valid_pair_kwargs())
    assert ok
    assert details["residual"] <= details["tolerance"]


def test_placebo_pair_rejects_wrong_delta():
    ok, _ = validate_placebo_pair(**valid_pair_kwargs(z_placebo=0.0, reconstructed_z_placebo=0.0))
    assert not ok


def test_placebo_pair_rejects_wrong_stream_with_correct_suffix():
    wrong_eta = provenance("channel2")
    wrong_eta["stream_id"] = wrong_eta["stream_id"].replace("/cell1/", "/cell2/")
    ok, details = validate_placebo_pair(**valid_pair_kwargs(eta_provenance_informative=wrong_eta))
    assert not ok
    assert details["reason"] in {3.0, 3.1}


def test_placebo_pair_rejects_wrong_draw_index():
    ok, details = validate_placebo_pair(**valid_pair_kwargs(eta_provenance_placebo=provenance("channel2", 1)))
    assert not ok
    assert details["reason"] in {3.0, 3.1}


def test_placebo_pair_rejects_missing_r_provenance():
    ok, details = validate_placebo_pair(**valid_pair_kwargs(r_provenance={}))
    assert not ok
    assert details["reason"] == 2.0


def test_placebo_pair_requires_independent_reconstruction_values():
    ok, details = validate_placebo_pair(**valid_pair_kwargs(reconstructed_z_informative=None))
    assert not ok
    assert details["reason"] == 5.0


def test_action_comparator_reports_first_mismatch():
    left = [{"time": 0, "applied_action": "S1"}, {"time": 1, "applied_action": "S1"}]
    right = [{"time": 0, "applied_action": "S1"}, {"time": 1, "applied_action": "S2"}]
    result = compare_action_sequences(left, right)
    assert not result.matched
    assert result.first_mismatch_time == 1
