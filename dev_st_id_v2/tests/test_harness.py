import pytest

from environment import HiddenState, WorldSpec
from evaluator import deterministic_noiseless_noise
from harness import simulate_episode
from integrity import validate_visible_packet

pytestmark = pytest.mark.simulation


def test_noiseless_episode_has_horizon_actions_and_no_audit_leak():
    world = WorldSpec("T", "target", HiddenState("V", 1, -0.3), "informative")
    result = simulate_episode(
        row_id="TEST", block_id=0, cell_id=1, arm="informative",
        policy_name="audit1_then_commit", world=world, noise=deterministic_noiseless_noise(),
    )
    assert len(result.actions) == 12
    assert result.actions[0].applied_action == "D12"
    assert len(result.audits) == 1
    assert result.audits[0].arrival_time == 3


def test_visible_packet_schema_is_validated_shape():
    packet = {"protocol_context": {"schema_version":"dev-st-id-v2.preregistration/0.3","horizon_steps":12,"actions":["B","S1","S2","S3","D12"],"ordinary_feedback_delay":1,"tie_order":["S1","S2","S3","B","D12"]}, "decision_time": 0, "actions": [], "feedback": [], "audits": [], "remaining_budget": 12}
    validate_visible_packet(packet)


def test_pure_noise_observations_equal_noise_when_zero_mean():
    world = WorldSpec("AT", "target", HiddenState("V", 1, -0.3), "pure_noise")
    result = simulate_episode(
        row_id="TEST", block_id=0, cell_id=1, arm="pure_noise",
        policy_name="fixed_S1", world=world, noise=deterministic_noiseless_noise(),
    )
    assert all(x.value == 0.0 for x in result.feedback)
