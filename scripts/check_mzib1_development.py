"""Development-only MZIB-1 integrity and resource runner.

Uses the public development root only. It does not access validation outcomes and
never performs efficacy analysis on development controller trajectories.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib02 import CellContext, fixed_sequence, make_cell_worlds, run_fixed_path, run_selector_path, target_query_noise
from marketzero.mzib1 import (
    CONTROLLERS,
    CANDIDATE_COUNT,
    COMMITTEE_SIZE,
    COVERAGE_QUERIES,
    EPSILON,
    FINAL_QUARTER_START,
    VALIDATION_COUNT,
    DEVELOPMENT_PROGRAMS,
    DEVELOPMENT_ROOT,
    EPISODES_PER_PROGRAM,
    PRACTICAL_MARGIN,
    PREREGISTRATION_SHA256,
    PROTOCOL_VERSION,
    SEMANTIC_POLICIES,
    EpisodeCounterfactual,
    MetaEpsilonController,
    analyze_crpl,
    bytes_digest,
    canonical_digest,
    controller_stream_commitments,
    counterfactual_records,
    crpl_stream_manifest,
    environment_metadata,
    evaluator_controller_streams,
    family_schedule,
    make_integrity_record,
    permutation_commitment,
    policy_permutation,
    policy_step_records,
    run_episode_counterfactual,
    schedule_commitment,
    serialize_crpl_evidence,
    simulate_controller,
    validate_crpl_records,
    write_crpl_evidence,
)
from marketzero.mzib1 import InvalidEvidenceError


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def process_tree_memory_bytes() -> int:
    # The implementation is intentionally single-process; ru_maxrss is exact for
    # that process. If workers are introduced this must become process-tree RSS.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def fake_counterfactuals(errors: list[list[float]]) -> list[EpisodeCounterfactual]:
    out = []
    for episode, vals in enumerate(errors):
        metrics = {}
        for policy, value in zip(SEMANTIC_POLICIES, vals):
            metrics[policy] = {
                "final_noisy_nrmse": float(value),
                "noiseless_normalized_rmse": float(value),
                "noiseless_unnormalized_rmse": float(value),
            }
        out.append(EpisodeCounterfactual(
            program=0,
            episode=episode,
            family="additive_sparse",
            metrics=metrics,
            coordinate_digests={p: f"x{episode}{p}" for p in SEMANTIC_POLICIES},
            outcome_digests={p: f"y{episode}{p}" for p in SEMANTIC_POLICIES},
            validation_digest=f"v{episode}",
            stream_commitments={},
            wall_time_seconds=0.0,
        ))
    return out


def integrity_fixture() -> dict[str, bool]:
    checks: dict[str, bool] = {}

    schedule = family_schedule(DEVELOPMENT_ROOT, "development", 0)
    checks["family_triplets_complete"] = len(schedule) == EPISODES_PER_PROGRAM and all(
        sorted(schedule[i:i + 3]) == sorted(["additive_sparse", "interaction_only", "regime_switch"])
        for i in range(0, EPISODES_PER_PROGRAM, 3)
    )
    perm = policy_permutation(DEVELOPMENT_ROOT, "development", 0)
    controller_streams = evaluator_controller_streams(DEVELOPMENT_ROOT, "development", 0)
    checks["policy_permutation_valid"] = sorted(int(x) for x in perm) == [0, 1, 2]

    one = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0])
    two = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0])
    checks["deterministic_low_level_replay"] = (
        one.coordinate_digests == two.coordinate_digests
        and one.outcome_digests == two.outcome_digests
        and one.metrics == two.metrics
    )
    shorter_validation = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0], validation_count_override=64)
    checks["validation_information_isolation"] = one.coordinate_digests == shorter_validation.coordinate_digests and one.validation_digest != shorter_validation.validation_digest

    # Controller boundary fixtures use synthetic counterfactuals, not efficacy data.
    base_errors = [[0.20 + 0.01 * policy + 0.0001 * episode for policy in range(3)] for episode in range(EPISODES_PER_PROGRAM)]
    base_cf = fake_counterfactuals(base_errors)
    base_rows = simulate_controller("meta_epsilon", base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
    changed_cf = fake_counterfactuals([row[:] for row in base_errors])
    sample = next(row for row in base_rows if int(row["episode"]) >= 3 and row["semantic_policy"] != "hybrid_original")
    changed_cf[int(sample["episode"])].metrics["hybrid_original"]["final_noisy_nrmse"] = -999.0
    changed_rows = simulate_controller("meta_epsilon", changed_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
    checks["unchosen_reward_invisible"] = base_rows == changed_rows

    first = MetaEpsilonController()
    second = MetaEpsilonController()
    for controller, reward in ((first, 0.0), (second, -100.0)):
        controller.observe(0, reward)
        controller.observe(1, 0.0)
    choice_first = first.choose(3, (0.5, 2))[0]
    choice_second = second.choose(3, (0.5, 2))[0]
    checks["chosen_reward_can_change_policy"] = choice_first != choice_second

    rows_a = simulate_controller("meta_epsilon", base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
    rows_b = simulate_controller("meta_epsilon", base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
    checks["controller_deterministic_replay"] = rows_a == rows_b
    uniform_rows = simulate_controller("uniform_random", base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
    fixed_rows = simulate_controller("fixed_label0", base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
    checks["semantic_label_mapping_consistent"] = all(
        row["semantic_policy"] == SEMANTIC_POLICIES[int(perm[int(row["label"])])]
        for rows in (uniform_rows, rows_a, fixed_rows)
        for row in rows
    )
    checks["fixed_label0_constant"] = all(int(row["label"]) == 0 for row in fixed_rows)
    checks["meta_initial_sweep_exact"] = [int(row["label"]) for row in rows_a[:3]] == [0, 1, 2]
    reversed_rows = {
        controller: simulate_controller(controller, base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
        for controller in reversed(list(CONTROLLERS))
    }
    forward_rows = {
        controller: simulate_controller(controller, base_cf, perm, "geometry_only", uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
        for controller in CONTROLLERS
    }
    checks["controller_execution_order_invariant"] = reversed_rows == forward_rows
    checks["sweep_initial_sweep_exact"] = [int(row["label"]) for row in forward_rows["sweep_then_greedy"][:3]] == [0, 1, 2]
    program_perms = [tuple(int(x) for x in policy_permutation(DEVELOPMENT_ROOT, "development", p)) for p in range(DEVELOPMENT_PROGRAMS)]
    checks["permutation_varies_across_development_programs"] = len(set(program_perms)) > 1

    # Low-level arms are mathematically independent even when evaluated in the
    # opposite order; shared noise arrays are inputs, not mutable state.
    arm_context = CellContext(DEVELOPMENT_ROOT, "development", 0, schedule[0])
    arm_world, _ = make_cell_worlds(arm_context)
    arm_fixed = fixed_sequence(arm_context, 48)
    arm_noise = target_query_noise(arm_context, 48)
    fixed_first = run_fixed_path(arm_world, arm_context, arm_fixed, arm_noise, 48)
    geo_first = run_selector_path(arm_world, arm_context, arm_fixed, arm_noise, 48, "geometry_only", "target")
    hyb_second = run_selector_path(arm_world, arm_context, arm_fixed, arm_noise, 48, "hybrid_original", "target")
    hyb_first = run_selector_path(arm_world, arm_context, arm_fixed, arm_noise, 48, "hybrid_original", "target")
    geo_second = run_selector_path(arm_world, arm_context, arm_fixed, arm_noise, 48, "geometry_only", "target")
    fixed_second = run_fixed_path(arm_world, arm_context, arm_fixed, arm_noise, 48)
    checks["low_level_arm_order_invariant"] = (
        fixed_first.coordinate_digest == fixed_second.coordinate_digest
        and geo_first.coordinate_digest == geo_second.coordinate_digest
        and hyb_second.coordinate_digest == hyb_first.coordinate_digest
        and canonical_digest(fixed_first.y.round(15).tolist()) == canonical_digest(fixed_second.y.round(15).tolist())
        and canonical_digest(geo_first.y.round(15).tolist()) == canonical_digest(geo_second.y.round(15).tolist())
        and canonical_digest(hyb_second.y.round(15).tolist()) == canonical_digest(hyb_first.y.round(15).tolist())
    )
    post_controller = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", 0, 0, schedule[0])
    checks["controller_actions_do_not_mutate_low_level"] = post_controller.coordinate_digests == one.coordinate_digests and post_controller.outcome_digests == one.outcome_digests

    valid_records = counterfactual_records(one)
    try:
        validate_crpl_records(valid_records)
        checks["compact_evidence_accepts_valid_records"] = True
    except InvalidEvidenceError:
        checks["compact_evidence_accepts_valid_records"] = False
    try:
        validate_crpl_records(valid_records + [dict(valid_records[0])])
        checks["duplicate_evidence_rejected"] = False
    except InvalidEvidenceError:
        checks["duplicate_evidence_rejected"] = True
    malformed = [dict(valid_records[0])]
    malformed[0].pop("final_noisy_nrmse")
    try:
        validate_crpl_records(malformed)
        checks["malformed_evidence_rejected"] = False
    except InvalidEvidenceError:
        checks["malformed_evidence_rejected"] = True

    checks["preregistration_hash_matches"] = bytes_digest(Path("docs/mzib1_cross_episode_preregistration.md").read_bytes()) == PREREGISTRATION_SHA256
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--programs", type=int, default=DEVELOPMENT_PROGRAMS)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/mzib1_development"))
    args = parser.parse_args()
    if int(args.programs) != DEVELOPMENT_PROGRAMS:
        raise ValueError(f"development requires exactly {DEVELOPMENT_PROGRAMS} programs")

    started = time.perf_counter()
    created = utc_now()
    checks = integrity_fixture()
    records = []
    policy_rows = []
    all_counterfactuals: dict[int, list[EpisodeCounterfactual]] = {}

    for program in range(DEVELOPMENT_PROGRAMS):
        schedule = family_schedule(DEVELOPMENT_ROOT, "development", program)
        perm = policy_permutation(DEVELOPMENT_ROOT, "development", program)
        controller_streams = evaluator_controller_streams(DEVELOPMENT_ROOT, "development", program)
        records.append({
            "record_type": "program_reference",
            "protocol_version": PROTOCOL_VERSION,
            "program": program,
            "family_schedule": list(schedule),
            "policy_permutation": [int(x) for x in perm],
            "schedule_digest": schedule_commitment(schedule),
            "policy_permutation_digest": permutation_commitment(perm),
            "uniform_choices": controller_streams["uniform"],
            "epsilon_exploration": controller_streams["epsilon"],
            "controller_stream_commitments": controller_stream_commitments(DEVELOPMENT_ROOT, "development", program),
        })
        cfs = []
        for episode, family in enumerate(schedule):
            cf = run_episode_counterfactual(DEVELOPMENT_ROOT, "development", program, episode, family, include_step_records=(program == 0))
            cfs.append(cf)
            rows = counterfactual_records(cf)
            records.extend(rows)
            records.extend(policy_step_records(cf))
            policy_rows.extend(rows)
        all_counterfactuals[program] = cfs
        elapsed = time.perf_counter() - started
        memory = process_tree_memory_bytes()
        if elapsed > 30 * 60:
            raise RuntimeError("development wall-clock cap exceeded")
        if memory > 8 * 1024**3:
            raise RuntimeError("development memory cap exceeded")

    # The oracle ceiling is data-dependent and validation-only. Development uses
    # a fixed dummy semantic policy solely to exercise controller plumbing; this
    # is not an oracle estimate and must not be interpreted as efficacy evidence.
    oracle_policy = "fixed_diversity"
    controller_rows = []
    for program in range(DEVELOPMENT_PROGRAMS):
        perm = policy_permutation(DEVELOPMENT_ROOT, "development", program)
        controller_streams = evaluator_controller_streams(DEVELOPMENT_ROOT, "development", program)
        for controller in CONTROLLERS:
            rows = simulate_controller(controller, all_counterfactuals[program], perm, oracle_policy, uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
            controller_rows.extend(rows)
            records.extend(rows)

    expected_policy_rows = DEVELOPMENT_PROGRAMS * EPISODES_PER_PROGRAM * len(SEMANTIC_POLICIES)
    expected_controller_rows = DEVELOPMENT_PROGRAMS * EPISODES_PER_PROGRAM * len(CONTROLLERS)
    checks["development_policy_row_count_exact"] = len(policy_rows) == expected_policy_rows
    checks["development_controller_row_count_exact"] = len(controller_rows) == expected_controller_rows
    expected_audit_steps = EPISODES_PER_PROGRAM * len(SEMANTIC_POLICIES) * 48
    checks["development_audit_step_rows_exact"] = sum(1 for r in records if r.get("record_type") == "policy_step" and r.get("program") == 0) == expected_audit_steps
    integrity = make_integrity_record("development", checks, "development_integrity_fixture")
    records.append(integrity)
    validate_crpl_records(records)
    metadata = {
        "record_type": "metadata",
        "protocol_version": PROTOCOL_VERSION,
        "research_only": True,
        "created_utc": created,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "development_root_commitment": bytes_digest(DEVELOPMENT_ROOT.encode("utf-8")),
        "programs": DEVELOPMENT_PROGRAMS,
        "episodes_per_program": EPISODES_PER_PROGRAM,
        "query_budget": 48,
        "validation_count": VALIDATION_COUNT,
        "candidate_count": CANDIDATE_COUNT,
        "committee_size": COMMITTEE_SIZE,
        "warm_prefix": COVERAGE_QUERIES,
        "epsilon": EPSILON,
        "final_quarter_start": FINAL_QUARTER_START,
        "semantic_policies": list(SEMANTIC_POLICIES),
        "controllers": list(CONTROLLERS),
        "practical_margin": PRACTICAL_MARGIN,
        "stream_manifest": crpl_stream_manifest(),
        "environment": environment_metadata(),
    }
    evidence_path = args.out_dir / f"mzib1_{args.label}_evidence.jsonl.gz"
    report_path = args.out_dir / f"mzib1_{args.label}_integrity_report.json"
    evidence = write_crpl_evidence(records, evidence_path, metadata)
    wall = time.perf_counter() - started
    memory = process_tree_memory_bytes()
    interaction_count = DEVELOPMENT_PROGRAMS * EPISODES_PER_PROGRAM * len(SEMANTIC_POLICIES) * 48
    report = {
        "event_type": "mzib1_development_integrity_report",
        "protocol_version": PROTOCOL_VERSION,
        "research_only": True,
        "created_utc": created,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "all_integrity_checks_pass": bool(all(checks.values())),
        "integrity_checks": checks,
        "resource_checks": {
            "development_wall_under_30_minutes": wall <= 30 * 60,
            "memory_under_8gib": memory <= 8 * 1024**3,
            "evidence_within_validation_cap": bool(evidence["compressed_bytes"] <= 104857600),
        },
        "wall_time_seconds": wall,
        "max_rss_bytes_current_process": memory,
        "programs": DEVELOPMENT_PROGRAMS,
        "episodes_per_program": EPISODES_PER_PROGRAM,
        "query_budget": 48,
        "validation_count": VALIDATION_COUNT,
        "candidate_count": CANDIDATE_COUNT,
        "committee_size": COMMITTEE_SIZE,
        "warm_prefix": COVERAGE_QUERIES,
        "epsilon": EPSILON,
        "final_quarter_start": FINAL_QUARTER_START,
        "low_level_interactions": interaction_count,
        "development_fixture_oracle_policy_not_data_dependent": oracle_policy,
        "efficacy_analysis_performed": False,
        "projected_validation": {
            "interaction_ratio_vs_development": (64 * 96 * 3 * 48) / interaction_count,
            "linear_wall_time_projection_seconds_at_measured_rate": wall * ((64 * 96 * 3 * 48) / interaction_count),
            "hard_wall_clock_cap_seconds": 10800,
            "hard_memory_cap_bytes": 8 * 1024**3,
        },
        "evidence": evidence,
        "environment": environment_metadata(),
    }
    if os.path.lexists(report_path):
        raise FileExistsError(f"refusing to overwrite report: {report_path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{report_path.name}.", suffix=".tmp", dir=report_path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            os.link(temp_path, report_path)
        except FileExistsError as exc:
            raise FileExistsError(f"refusing to overwrite report: {report_path}") from exc
    finally:
        temp_path.unlink(missing_ok=True)
    print(json.dumps({"all_integrity_checks_pass": report["all_integrity_checks_pass"], "evidence": str(evidence_path), "report": str(report_path), "wall_time_seconds": wall}, sort_keys=True))
    return 0 if all(checks.values()) and all(report["resource_checks"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
