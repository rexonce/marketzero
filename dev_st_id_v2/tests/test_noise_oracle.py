import numpy as np

from noise_oracle import (
    CELL_ID_AT_N0,
    CELL_ID_T_NSYM,
    NUMPY_VERSION_REQUIRED,
    draw_performance_noise,
    stream_identifier,
)


def test_cell_id_mappings_are_unique():
    assert len(set(CELL_ID_AT_N0.values())) == 4
    assert len(set(CELL_ID_T_NSYM.values())) == 8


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


def test_frozen_numpy_version_and_stream_identifier_format():
    assert NUMPY_VERSION_REQUIRED == "2.2.6"
    sid = stream_identifier(
        purpose="performance", family="AT", timing="target", cell=1, replicate=0,
        noise_channel="shared_audit_eta",
    )
    assert sid == "seed20261221/purpose1/family2/timing1/cell1/replicate0/channel2"
