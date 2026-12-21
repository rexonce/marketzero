import pytest

from environment import HiddenState, WorldSpec
from evaluator import deterministic_noiseless_noise
from harness import simulate_episode

pytestmark = pytest.mark.simulation


def test_not_applicable_no_audit_row_does_not_compute_audit_delay():
    world = WorldSpec("T", "not_applicable", HiddenState("V", 1, -0.3), "not_used")
    result = simulate_episode(
        row_id="GEOMETRIC_TEST", block_id=0, cell_id=1, arm="noiseless",
        policy_name="geometric3_diagnostic", world=world, noise=deterministic_noiseless_noise(),
    )
    assert len(result.actions) == 12
    assert result.audits == ()
