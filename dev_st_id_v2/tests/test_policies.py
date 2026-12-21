from policies import (
    audit1_then_commit,
    fixed_s1,
    geometric3_diagnostic,
    pair_abs12_structure_aware,
)


def packet(t, feedback=(), audits=()):
    return {
        "decision_time": t,
        "actions": [],
        "feedback": list(feedback),
        "audits": list(audits),
        "remaining_budget": 12 - t,
    }


def test_audit1_requests_once_then_commits():
    assert audit1_then_commit(packet(0)) == "D12"
    assert audit1_then_commit(packet(1)) == "S1"
    audits = [{"request_time": 0, "arrival_time": 3, "z": 0.1}]
    assert audit1_then_commit(packet(3, audits=audits)) == "S1"
    audits[0]["z"] = -0.1
    assert audit1_then_commit(packet(3, audits=audits)) == "S2"


def test_fixed_policy_is_constant():
    assert fixed_s1(packet(0)) == "S1"
    assert fixed_s1(packet(11)) == "S1"


def test_pair_abs12_selects_larger_absolute_first_two_feedback():
    fb = [
        {"action_time": 0, "action": "S1", "value": -0.2, "arrival_time": 1},
        {"action_time": 1, "action": "S2", "value": 0.7, "arrival_time": 2},
    ]
    assert pair_abs12_structure_aware(packet(2, feedback=fb)) == "S2"
    fb[0]["value"] = -0.9
    assert pair_abs12_structure_aware(packet(2, feedback=fb)) == "S1"


def test_geometric_policy_noiseless_example():
    fb = [
        {"action_time": 0, "action": "S1", "value": 0.5, "arrival_time": 1},
        {"action_time": 1, "action": "S2", "value": -0.1, "arrival_time": 2},
        {"action_time": 2, "action": "S3", "value": -1.2, "arrival_time": 3},
    ]
    assert geometric3_diagnostic(packet(3, feedback=fb)) == "S1"
