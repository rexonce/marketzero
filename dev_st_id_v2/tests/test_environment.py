import pytest

from environment import (
    HiddenState,
    WorldSpec,
    audit_arrival_time,
    ordinary_observation_mean,
    specialist_qualities,
    utility_of_action,
    world_qualities,
)


def test_specialist_quality_tables_and_offset():
    qv = specialist_qualities(HiddenState("V", 1, 0.3))
    qi = specialist_qualities(HiddenState("I", 1, -0.3))
    assert qv == {"S1": pytest.approx(1.1), "S2": pytest.approx(0.5), "S3": pytest.approx(-0.6)}
    assert qi == {"S1": pytest.approx(-0.1), "S2": pytest.approx(0.5), "S3": pytest.approx(-1.2)}


def test_audit_timing_contract():
    assert audit_arrival_time(0, "target") == 3
    assert audit_arrival_time(0, "slow") == 6
    assert audit_arrival_time(0, "late") == 12


def test_nsym_inversion_preserves_observation_mean_and_inverts_quality():
    base = WorldSpec("NSYM", "target", HiddenState("V", 1, -0.3), "pure_noise")
    inv = base.inverted_nsym()
    for action in ("S1", "S2", "S3"):
        assert ordinary_observation_mean(base, action) == ordinary_observation_mean(inv, action)
        assert world_qualities(base)[action] == -world_qualities(inv)[action]


def test_d12_quality_is_cost():
    world = WorldSpec("T", "target", HiddenState("V", 1, -0.3), "pure_noise")
    assert utility_of_action(world, "D12") == -0.05
