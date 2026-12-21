"""Run development-only MZIB-0.2 integrity and resource checks.

This script never reads or generates official validation outcomes. It uses only
the public development root and reports correctness/feasibility, not efficacy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib import HiddenLawWorld
from marketzero.mzib02 import (
    DEVELOPMENT_ROOT,
    PROTOCOL_VERSION,
    TARGET_ARMS,
    WORLD_FAMILIES,
    CellContext,
    canonical_digest,
    environment_metadata,
    episode_rows,
    make_integrity_record,
    run_cell,
    provenance_metadata,
    root_text_commitment,
    run_development_cells,
    target_query_noise,
    validate_grid,
    validate_records,
    write_evidence_bundle,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clone_world(world: HiddenLawWorld, scale: float, noise_scale: float) -> HiddenLawWorld:
    return HiddenLawWorld(world.family, world.seed, noise_scale, np.asarray(world.coefficients) * scale, world.input_dim)


def coords(cell):
    return {arm: ep.path.x.copy() for arm, ep in cell.episodes.items()}


def strip_timing(records):
    out = []
    for record in records:
        row = dict(record)
        row.pop("selector_time_seconds", None)
        row.pop("evaluation_time_seconds", None)
        row.pop("acquisition_time_seconds", None)
        out.append(row)
    return out


def expect_error(fn, text: str) -> bool:
    try:
        fn()
    except ValueError as exc:
        return text in str(exc)
    return False


def integrity_fixture() -> dict[str, bool]:
    ctx = CellContext(DEVELOPMENT_ROOT, "development", 0, "additive_sparse")
    kwargs = {"budget": 16, "validation_count": 64, "include_audit": False}
    base = run_cell(ctx, **kwargs)
    checks: dict[str, bool] = {}

    fixed_prefix = base.episodes["fixed_diversity"].path.x[:12]
    checks["shared_prefix"] = all(np.array_equal(base.episodes[arm].path.x[:12], fixed_prefix) for arm in ("geometry_only", "hybrid_original", "ghost_replay"))
    checks["ghost_matches_donor_coordinates"] = bool(np.array_equal(base.episodes["ghost_replay"].path.x, base.donor_path.x))

    stream_sets = {}
    for record in base.records:
        if record.get("record_type") == "step" and record.get("query_index", 0) >= 12 and record.get("selection_source") in {"geometry_only", "hybrid_original"}:
            stream_sets.setdefault(record["query_index"], set()).add((record["candidate_digest"], record["committee_digest"]))
    checks["candidate_pool_identity"] = bool(stream_sets) and all(len({candidate for candidate, _ in values}) == 1 for values in stream_sets.values())
    checks["committee_stream_identity"] = bool(stream_sets) and all(len({committee for _, committee in values}) == 1 for values in stream_sets.values())

    changed_target = clone_world(base.target_world, 0.65, base.target_world.noise_scale * 1.2)
    target_intervened = run_cell(ctx, target_world_override=changed_target, **kwargs)
    checks["target_intervention_boundary"] = all(np.array_equal(coords(base)[arm], coords(target_intervened)[arm]) for arm in ("fixed_diversity", "geometry_only", "ghost_replay"))

    changed_donor = clone_world(base.donor_world, -0.7, base.donor_world.noise_scale * 1.1)
    donor_intervened = run_cell(ctx, donor_world_override=changed_donor, **kwargs)
    checks["donor_intervention_boundary"] = all(np.array_equal(coords(base)[arm], coords(donor_intervened)[arm]) for arm in ("fixed_diversity", "geometry_only", "hybrid_original"))
    checks["donor_intervention_replays_changed_donor"] = bool(np.array_equal(donor_intervened.episodes["ghost_replay"].path.x, donor_intervened.donor_path.x))

    noise = target_query_noise(ctx, 16)
    twin_donor = HiddenLawWorld(base.target_world.family, base.donor_world.seed, base.target_world.noise_scale, base.target_world.coefficients.copy(), base.target_world.input_dim)
    twin = run_cell(ctx, donor_world_override=twin_donor, target_noise_override=noise, donor_noise_override=noise.copy(), **kwargs)
    checks["identical_twin_coordinates"] = bool(np.array_equal(twin.episodes["hybrid_original"].path.x, twin.episodes["ghost_replay"].path.x))
    checks["identical_twin_score"] = abs(twin.episodes["hybrid_original"].final_noisy_nrmse - twin.episodes["ghost_replay"].final_noisy_nrmse) <= 1e-12

    rng = np.random.default_rng(999)
    altered_validation = (rng.uniform(-1.0, 1.0, (64, 4)), rng.normal(0.0, 1.0, 64))
    altered = run_cell(ctx, validation_override=altered_validation, **kwargs)
    checks["validation_information_isolation"] = all(np.array_equal(coords(base)[arm], coords(altered)[arm]) for arm in TARGET_ARMS)

    reverse = run_cell(ctx, arm_order=tuple(reversed(TARGET_ARMS)), **kwargs)
    checks["arm_execution_order_invariance"] = all(np.array_equal(coords(base)[arm], coords(reverse)[arm]) for arm in TARGET_ARMS)

    second = run_cell(ctx, **kwargs)
    checks["deterministic_replay"] = canonical_digest(strip_timing(base.records)) == canonical_digest(strip_timing(second.records))

    try:
        validate_records(base.records)
        checks["evidence_schema_accepts_valid_records"] = True
    except ValueError:
        checks["evidence_schema_accepts_valid_records"] = False
    first_step = next(record for record in base.records if record.get("record_type") == "step")
    malformed = [dict(first_step)]
    malformed[0].pop("coordinate", None)
    checks["malformed_evidence_rejected"] = expect_error(lambda: validate_records(malformed), "missing required field")
    checks["duplicate_evidence_rejected"] = expect_error(lambda: validate_records(base.records + [dict(base.records[-1])]), "duplicate step")

    rows = []
    for family in WORLD_FAMILIES:
        for arm in TARGET_ARMS:
            rows.append({"block": 0, "family": family, "arm": arm})
    checks["cartesian_grid_accepts_complete_fixture"] = not expect_error(lambda: validate_grid(rows, blocks=1), "")
    checks["missing_grid_rejected"] = expect_error(lambda: validate_grid(rows[:-1], blocks=1), "incomplete")
    checks["duplicate_grid_rejected"] = expect_error(lambda: validate_grid(rows + [rows[0]], blocks=1), "duplicate")
    return checks


def process_tree_memory_bytes() -> int:
    # Linux ru_maxrss is KiB for the current process. Child worker peak memory is
    # included only when child usage is explicitly aggregated by the runner.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--validation-count", type=int, default=512)
    parser.add_argument("--out-dir", type=Path, default=Path("results/mzib02_development"))
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    if args.blocks < 1 or args.blocks > 12:
        raise ValueError("development checks may use only 1..12 disjoint development blocks")

    started = time.perf_counter()
    created = utc_now()
    checks = integrity_fixture()
    cells = run_development_cells(range(args.blocks), budget=args.budget, validation_count=args.validation_count, include_audit=True)
    records = []
    for cell in cells:
        validate_records(cell.records)
        records.extend(cell.records)
    records.append(make_integrity_record("development", checks, "development_integrity_fixture"))
    validate_records(records)
    rows = episode_rows(cells)
    # Deliberately no efficacy analysis here: development data are correctness fixtures only.
    label = args.label or datetime.now(timezone.utc).strftime("dev_%Y%m%dT%H%M%SZ")
    metadata = {
        **provenance_metadata({"development_root_public_sha256": root_text_commitment(DEVELOPMENT_ROOT)}),
        "record_type": "metadata",
        "protocol_version": PROTOCOL_VERSION,
        "research_only": True,
        "official_validation_authorized": False,
        "created_utc": created,
        "development_root_public": DEVELOPMENT_ROOT,
        "blocks": int(args.blocks),
        "budget": int(args.budget),
        "validation_count": int(args.validation_count),
        "integrity_checks": checks,
        "environment": environment_metadata(),
        "deterministic_tolerance": {"identical_twin_abs": 1e-12},
        "timer_scope": "phase wall clock from before first development query until after evidence bundle serialization closes",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = args.out_dir / f"mzib02_{label}_evidence.jsonl.gz"
    evidence = write_evidence_bundle(records, evidence_path, metadata)
    wall = time.perf_counter() - started
    memory = process_tree_memory_bytes()
    projected_wall = wall * (144.0 / float(args.blocks))
    projected_evidence = int(evidence["compressed_bytes"] * (144.0 / float(args.blocks)))
    grid_queries = int(args.blocks) * len(WORLD_FAMILIES) * (len(TARGET_ARMS) + 1) * int(args.budget)
    fixture_queries = 7 * (len(TARGET_ARMS) + 1) * 16
    query_accounting = {
        "development_grid_queries": grid_queries,
        "integrity_fixture_logical_queries": fixture_queries,
        "total_logical_evaluations": grid_queries + fixture_queries,
        "integrity_fixture_preregistered_cap": 560,
        "interpretation": "integrity probes are non-inferential correctness fixtures outside the experimental grid interaction count but inside wall/memory resource measurement",
    }
    resource_checks = {
        "development_wall_within_30_minutes": bool(wall <= 30 * 60),
        "integrity_fixture_queries_within_preregistered_cap": bool(fixture_queries <= 560),
        "development_memory_within_8_gib_current_process": bool(memory <= 8 * 1024**3),
        "projected_validation_wall_within_3_hours": bool(projected_wall <= 3 * 60 * 60),
        "projected_validation_evidence_within_100_mib": bool(projected_evidence <= 104_857_600),
    }
    report = {
        "event_type": "mzib02_development_integrity_report",
        "research_only": True,
        "official_validation_authorized": False,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "integrity_checks": checks,
        "resource_checks": resource_checks,
        "all_integrity_checks_pass": bool(all(checks.values()) and all(resource_checks.values())),
        "development_cells": len(cells),
        "blocks": int(args.blocks),
        "budget": int(args.budget),
        "validation_count": int(args.validation_count),
        "target_episode_rows": len(rows),
        "evidence_records": len(records),
        "wall_time_seconds": wall,
        "max_rss_bytes_current_process": memory,
        "environment": environment_metadata(),
        "evidence": evidence,
        "query_accounting": query_accounting,
        "projected_validation": {
            "block_ratio_vs_12_block_development": 144.0 / float(args.blocks),
            "linear_wall_time_projection_seconds_at_measured_rate": projected_wall,
            "linear_compressed_evidence_projection_bytes": projected_evidence,
            "hard_wall_clock_cap_seconds": 3 * 60 * 60,
            "hard_memory_cap_bytes": 8 * 1024**3,
            "hard_evidence_cap_bytes": 104_857_600,
        },
    }
    report_path = args.out_dir / f"mzib02_{label}_integrity_report.json"
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite report: {report_path}")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "evidence": evidence["path"], "all_integrity_checks_pass": report["all_integrity_checks_pass"], "wall_time_seconds": wall}, sort_keys=True))
    return 0 if report["all_integrity_checks_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
