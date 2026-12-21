"""Performance-stream tests are separated because they generate random samples.

They must not run under any future authorization limited to static tests or
non-performance fixture tests.
"""

import numpy as np
import pytest

from noise_oracle import draw_performance_noise

pytestmark = pytest.mark.performance_noise


def test_same_identifiers_reproduce_same_bundle():
    a = draw_performance_noise(family="T", timing="target", cell=1, replicate=0)
    b = draw_performance_noise(family="T", timing="target", cell=1, replicate=0)
    np.testing.assert_array_equal(a.epsilon, b.epsilon)
    assert a.eta == b.eta
    assert a.placebo_r == b.placebo_r
    assert a.provenance == b.provenance


def test_noise_shape_and_no_arm_or_policy_identity():
    noise = draw_performance_noise(family="AT", timing="target", cell=1, replicate=3)
    assert noise.epsilon.shape == (12, 4)
    assert noise.epsilon.dtype == np.float64
    assert noise.placebo_r in {-1, 1}
    assert "arm" not in noise.provenance
    assert "policy" not in noise.provenance


def test_distinct_replicates_have_distinct_noise():
    a = draw_performance_noise(family="T", timing="target", cell=1, replicate=0)
    b = draw_performance_noise(family="T", timing="target", cell=1, replicate=1)
    assert not np.array_equal(a.epsilon, b.epsilon)
