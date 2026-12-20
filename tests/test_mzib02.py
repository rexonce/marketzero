import json

import numpy as np
import pytest

from marketzero.mzib import HiddenLawWorld
from marketzero.mzib02 import (
    DEVELOPMENT_ROOT,
    PREREGISTRATION_SHA256,
    TARGET_ARMS,
    WORLD_FAMILIES,
    CellContext,
    analyze_validation_rows,
    canonical_digest,
    candidate_pool,
    committee_indices,
    run_cell,
    target_query_noise,
    validate_grid,
    provenance_metadata,
    root_text_commitment,
    stream_manifest_sha256,
    validate_records,
    write_evidence_bundle,
)

CTX = CellContext(DEVELOPMENT_ROOT, "development", 0, "additive_sparse")


def small_cell(**kwargs):
    defaults = {"budget": 16, "validation_count": 64, "include_audit": False}
    defaults.update(kwargs)
    return run_cell(CTX, **defaults)


def clone_world(world: HiddenLawWorld, scale: float = 1.0, noise_scale: float | None = None) -> HiddenLawWorld:
    return HiddenLawWorld(
        family=world.family,
        seed=world.seed,
        noise_scale=float(world.noise_scale if noise_scale is None else noise_scale),
        coefficients=np.asarray(world.coefficients, dtype=float) * float(scale),
        input_dim=world.input_dim,
    )


def coordinate_map(cell):
    return {arm: ep.path.x.copy() for arm, ep in cell.episodes.items()}


def test_shared_prefix_and_ghost_replay_identity():
    cell = small_cell()
    fixed_prefix = cell.episodes["fixed_diversity"].path.x[:12]
    for arm in ("geometry_only", "hybrid_original", "ghost_replay"):
        np.testing.assert_array_equal(cell.episodes[arm].path.x[:12], fixed_prefix)
    np.testing.assert_array_equal(cell.episodes["ghost_replay"].path.x, cell.donor_path.x)


def test_candidate_and_committee_streams_are_identical_across_hybrid_geometry_and_donor():
    cell = small_cell()
    by_key = {}
    for record in cell.records:
        if record.get("record_type") == "step" and record.get("query_index", 0) >= 12 and record.get("selection_source") in {"geometry_only", "hybrid_original"}:
            key = (record["query_index"])
            by_key.setdefault(key, []).append((record["candidate_digest"], record["committee_digest"]))
    for values in by_key.values():
        assert len(values) >= 3  # target geometry, target hybrid and donor hybrid
        assert len(set(values)) == 1


def test_target_intervention_does_not_move_fixed_geometry_or_ghost_coordinates():
    baseline = small_cell()
    changed_target = clone_world(baseline.target_world, scale=0.65, noise_scale=baseline.target_world.noise_scale * 1.2)
    intervened = small_cell(target_world_override=changed_target)
    for arm in ("fixed_diversity", "geometry_only", "ghost_replay"):
        np.testing.assert_array_equal(coordinate_map(baseline)[arm], coordinate_map(intervened)[arm])


def test_donor_intervention_does_not_move_target_control_paths_and_ghost_matches_donor():
    baseline = small_cell()
    changed_donor = clone_world(baseline.donor_world, scale=-0.7, noise_scale=baseline.donor_world.noise_scale * 1.1)
    intervened = small_cell(donor_world_override=changed_donor)
    for arm in ("fixed_diversity", "geometry_only", "hybrid_original"):
        np.testing.assert_array_equal(coordinate_map(baseline)[arm], coordinate_map(intervened)[arm])
    np.testing.assert_array_equal(intervened.episodes["ghost_replay"].path.x, intervened.donor_path.x)


def test_identical_twin_hybrid_and_ghost_are_numerically_identical():
    base = small_cell()
    noise = target_query_noise(CTX, 16)
    twin_donor = HiddenLawWorld(
        family=base.target_world.family,
        seed=base.donor_world.seed,
        noise_scale=base.target_world.noise_scale,
        coefficients=base.target_world.coefficients.copy(),
        input_dim=base.target_world.input_dim,
    )
    twin = small_cell(donor_world_override=twin_donor, target_noise_override=noise, donor_noise_override=noise.copy())
    np.testing.assert_allclose(twin.episodes["hybrid_original"].path.x, twin.episodes["ghost_replay"].path.x, atol=0.0, rtol=0.0)
    assert twin.episodes["hybrid_original"].final_noisy_nrmse == pytest.approx(twin.episodes["ghost_replay"].final_noisy_nrmse, abs=1e-12)


def test_validation_information_isolated_from_acquisition_paths():
    baseline = small_cell()
    rng = np.random.default_rng(999)
    x_val = rng.uniform(-1.0, 1.0, (64, 4))
    y_val = rng.normal(0.0, 1.0, 64)
    altered = small_cell(validation_override=(x_val, y_val))
    for arm in TARGET_ARMS:
        np.testing.assert_array_equal(coordinate_map(baseline)[arm], coordinate_map(altered)[arm])


def test_arm_execution_order_invariance():
    forward = small_cell()
    reverse = small_cell(arm_order=tuple(reversed(TARGET_ARMS)))
    for arm in TARGET_ARMS:
        np.testing.assert_array_equal(coordinate_map(forward)[arm], coordinate_map(reverse)[arm])
        assert forward.episodes[arm].final_noisy_nrmse == pytest.approx(reverse.episodes[arm].final_noisy_nrmse, abs=1e-12)


def strip_timing(records):
    stripped = []
    for record in records:
        row = dict(record)
        row.pop("selector_time_seconds", None)
        row.pop("evaluation_time_seconds", None)
        row.pop("acquisition_time_seconds", None)
        stripped.append(row)
    return stripped


def test_deterministic_replay_reproduces_coordinates_outcomes_and_records_except_timings():
    first = small_cell()
    second = small_cell()
    for arm in TARGET_ARMS:
        np.testing.assert_array_equal(coordinate_map(first)[arm], coordinate_map(second)[arm])
        np.testing.assert_array_equal(first.episodes[arm].path.y, second.episodes[arm].path.y)
    assert canonical_digest(strip_timing(first.records)) == canonical_digest(strip_timing(second.records))


def test_grid_enforcement_rejects_missing_duplicate_and_extra_cells():
    rows = []
    for family in WORLD_FAMILIES:
        for arm in TARGET_ARMS:
            rows.append({"block": 0, "family": family, "arm": arm})
    validate_grid(rows, blocks=1)
    with pytest.raises(ValueError, match="duplicate"):
        validate_grid(rows + [rows[0]], blocks=1)
    with pytest.raises(ValueError, match="incomplete"):
        validate_grid(rows[:-1], blocks=1)
    with pytest.raises(ValueError, match="incomplete"):
        validate_grid(rows + [{"block": 1, "family": "null", "arm": "fixed_diversity"}], blocks=1)


def test_malformed_and_duplicate_evidence_rejected():
    cell = small_cell()
    validate_records(cell.records)
    first_step = next(record for record in cell.records if record.get("record_type") == "step")
    broken = [dict(first_step)]
    broken[0].pop("coordinate", None)
    with pytest.raises(ValueError, match="missing required field"):
        validate_records(broken)
    duplicate = cell.records + [dict(cell.records[-1])]
    with pytest.raises(ValueError, match="duplicate step"):
        validate_records(duplicate)
    missing_reference = [record for record in cell.records if record.get("record_type") != "validation_reference"]
    with pytest.raises(ValueError, match="validation_reference"):
        validate_records(missing_reference)
    missing_step = [record for record in cell.records if not (record.get("record_type") == "step" and record.get("arm") == "fixed_diversity" and record.get("query_index") == 0)]
    with pytest.raises(ValueError, match="expected 16 steps"):
        validate_records(missing_step)


def test_scientific_provenance_contains_frozen_digests():
    provenance = provenance_metadata({"development_root_public_sha256": root_text_commitment(DEVELOPMENT_ROOT)})
    assert provenance["preregistration_sha256"] == PREREGISTRATION_SHA256
    assert provenance["stream_manifest_sha256"] == "3a6f09a68747834ca5b8b7734b00783ddef38cf239251a7eb3e2e92dad3ba220"
    assert provenance["root_commitments"]["development_root_public_sha256"] == "de3842dc120b88d025e26f7bb451de1dd460ad62783f4474ae02762dacf532cf"


def test_null_constant_signal_has_no_noiseless_normalized_error():
    for block in (1, 11):
        cell = run_cell(CellContext(DEVELOPMENT_ROOT, "development", block, "null"), budget=16, validation_count=64, include_audit=False)
        for episode in cell.episodes.values():
            assert episode.noiseless_normalized_rmse is None
            assert np.isfinite(episode.noiseless_unnormalized_rmse)


def synthetic_rows(errors):
    rows = []
    for family in WORLD_FAMILIES:
        for arm in TARGET_ARMS:
            rows.append({
                "block": 0,
                "family": family,
                "arm": arm,
                "final_noisy_nrmse": errors[arm],
                "noiseless_normalized_rmse": errors[arm],
                "noiseless_unnormalized_rmse": errors[arm],
                "postwarmup_mean_noisy_nrmse": errors[arm],
                "claimed_law": False,
            })
    return rows


def test_analysis_decisions_and_arithmetic_identity_on_constant_fixture():
    rows = synthetic_rows({"fixed_diversity": 0.20, "geometry_only": 0.18, "hybrid_original": 0.10, "ghost_replay": 0.11})
    out = analyze_validation_rows(rows, blocks=1, bootstrap_draws=16)
    assert out["decisions"]["A_committee_efficacy"] == "PASS"
    assert out["decisions"]["B_episode_specific_feedback"] == "POSITIVE"
    assert out["contrasts"]["A"]["mean"] == pytest.approx(0.08)
    assert out["contrasts"]["B"]["mean"] == pytest.approx(0.01)
    assert out["contrasts"]["C"]["mean"] == pytest.approx(0.07)
    assert out["arithmetic_identity_max_abs_error"] == pytest.approx(0.0)
    assert out["bootstrap"]["shape"] == [16, 1]


def test_evidence_bundle_is_append_only_gzip_and_reports_size(tmp_path):
    cell = small_cell()
    path = tmp_path / "evidence.jsonl.gz"
    metadata = {"protocol_version": "MZIB02-SCIENCE-v1.1", "research_only": True}
    info = write_evidence_bundle(cell.records, path, metadata)
    assert info["compressed_bytes"] > 0
    assert info["within_validation_cap"]
    with pytest.raises(FileExistsError):
        write_evidence_bundle(cell.records, path, metadata)
