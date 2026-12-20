"""Official MZIB-1 cross-episode validation runner.

Unusable without an external private validation-root file, its published
commitment, explicit authorization, and a passing frozen development report.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import resource
import stat
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib1 import (
    CONTROLLERS,
    CANDIDATE_COUNT,
    COMMITTEE_SIZE,
    COVERAGE_QUERIES,
    EPSILON,
    FINAL_QUARTER_START,
    VALIDATION_COUNT,
    EPISODES_PER_PROGRAM,
    EVIDENCE_CAP_BYTES,
    PRACTICAL_MARGIN,
    PREREGISTRATION_SHA256,
    PROTOCOL_VERSION,
    SEMANTIC_POLICIES,
    VALIDATION_PROGRAMS,
    analyze_crpl,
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
    select_oracle_policy,
    serialize_crpl_evidence,
    simulate_controller,
    validate_crpl_records,
)
from marketzero.mzib02 import InvalidResourceError


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def unique_temporary_path(final_path: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=f".{final_path.name}.", suffix=".tmp", dir=final_path.parent)
    os.close(fd)
    return Path(name)


def path_or_dangling_symlink_exists(path: Path) -> bool:
    return os.path.lexists(path)


def python_release(version_text: object) -> object:
    return version_text.split(maxsplit=1)[0] if isinstance(version_text, str) else version_text


def link_without_overwrite(temp_path: Path, final_path: Path) -> None:
    try:
        os.link(temp_path, final_path)
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite validation artifact: {final_path}") from exc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root-file", type=Path, required=True)
    parser.add_argument("--validation-root-commitment", required=True)
    parser.add_argument("--validation-authorization-token", required=True)
    parser.add_argument("--development-integrity-report", type=Path, required=True)
    parser.add_argument("--development-integrity-report-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/mzib1_validation"))
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    if args.validation_authorization_token != "OFFICIAL_VALIDATION_AUTHORIZED":
        raise PermissionError("official validation token missing or incorrect")
    root_text = args.validation_root_file.read_text(encoding="utf-8").strip()
    if len(root_text) != 64 or any(ch not in "0123456789abcdef" for ch in root_text):
        raise ValueError("validation root must be exactly 64 lowercase hexadecimal characters")
    actual_commitment = hashlib.sha256(root_text.encode("utf-8")).hexdigest()
    if actual_commitment != args.validation_root_commitment.lower():
        raise PermissionError("validation root does not match published commitment")
    if args.validation_root_file.resolve().is_relative_to(Path(__file__).resolve().parent.parent):
        raise PermissionError("private validation root file must live outside the repository")
    root_mode = stat.S_IMODE(args.validation_root_file.stat().st_mode)
    if root_mode & 0o077:
        raise PermissionError("private validation root file must not be readable by group or others")

    expected_report_sha = args.development_integrity_report_sha256.lower()
    if len(expected_report_sha) != 64 or any(ch not in "0123456789abcdef" for ch in expected_report_sha):
        raise ValueError("development integrity report commitment must be 64 lowercase hexadecimal characters")
    report_bytes = args.development_integrity_report.read_bytes()
    actual_report_sha = hashlib.sha256(report_bytes).hexdigest()
    if actual_report_sha != expected_report_sha:
        raise PermissionError("development integrity report does not match published commitment")
    development_report = json.loads(report_bytes.decode("utf-8"))
    current_environment = environment_metadata()
    integrity_checks = development_report.get("integrity_checks") or {}
    integrity_requirements = [
        development_report.get("protocol_version") == PROTOCOL_VERSION,
        development_report.get("event_type") == "mzib1_development_integrity_report",
        development_report.get("preregistration_sha256") == PREREGISTRATION_SHA256,
        development_report.get("all_integrity_checks_pass") is True,
        integrity_checks.get("deterministic_low_level_replay") is True,
        integrity_checks.get("validation_information_isolation") is True,
        integrity_checks.get("unchosen_reward_invisible") is True,
        integrity_checks.get("chosen_reward_can_change_policy") is True,
        development_report.get("programs") == 6,
        development_report.get("episodes_per_program") == EPISODES_PER_PROGRAM,
        development_report.get("query_budget") == 48,
        development_report.get("validation_count") == VALIDATION_COUNT,
        development_report.get("candidate_count") == CANDIDATE_COUNT,
        development_report.get("committee_size") == COMMITTEE_SIZE,
        development_report.get("warm_prefix") == COVERAGE_QUERIES,
        development_report.get("epsilon") == EPSILON,
        development_report.get("final_quarter_start") == FINAL_QUARTER_START,
        development_report.get("efficacy_analysis_performed") is False,
        (development_report.get("environment") or {}).get("source_file_sha256") == current_environment.get("source_file_sha256"),
        python_release((development_report.get("environment") or {}).get("python_version")) == python_release(current_environment.get("python_version")),
        (development_report.get("environment") or {}).get("numpy_version") == current_environment.get("numpy_version"),
        (development_report.get("environment") or {}).get("scipy_version") == current_environment.get("scipy_version"),
    ]
    if not all(integrity_requirements):
        raise PermissionError("official validation requires a passing complete MZIB-1 development integrity report at the same source-file digests and frozen numerical environment")

    started = time.perf_counter()
    created = utc_now()
    records = []
    policy_rows = []
    all_counterfactuals = {}
    for program in range(VALIDATION_PROGRAMS):
        schedule = family_schedule(root_text, "validation", program)
        perm = policy_permutation(root_text, "validation", program)
        controller_streams = evaluator_controller_streams(root_text, "validation", program)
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
            "controller_stream_commitments": controller_stream_commitments(root_text, "validation", program),
        })
        cfs = []
        for episode, family in enumerate(schedule):
            cf = run_episode_counterfactual(root_text, "validation", program, episode, family, include_step_records=(program < 2))
            cfs.append(cf)
            rows = counterfactual_records(cf)
            records.extend(rows)
            records.extend(policy_step_records(cf))
            policy_rows.extend(rows)
        all_counterfactuals[program] = cfs
        elapsed = time.perf_counter() - started
        memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        if elapsed > 3 * 60 * 60:
            raise InvalidResourceError("validation wall-clock cap exceeded")
        if memory > 8 * 1024**3:
            raise InvalidResourceError("validation memory cap exceeded")

    oracle_policy, _ = select_oracle_policy(policy_rows)
    controller_rows = []
    for program in range(VALIDATION_PROGRAMS):
        perm = policy_permutation(root_text, "validation", program)
        controller_streams = evaluator_controller_streams(root_text, "validation", program)
        for controller in CONTROLLERS:
            rows = simulate_controller(controller, all_counterfactuals[program], perm, oracle_policy, uniform_draws=controller_streams["uniform"], epsilon_stream=controller_streams["epsilon"])
            controller_rows.extend(rows)
            records.extend(rows)

    integrity_record = make_integrity_record("validation", integrity_checks, "certified_development_integrity_report")
    integrity_record.update({
        "development_integrity_report_sha256": expected_report_sha,
        "development_integrity_source_revision": (development_report.get("environment") or {}).get("git_revision"),
    })
    records.append(integrity_record)
    expected_audit_steps = EPISODES_PER_PROGRAM * len(SEMANTIC_POLICIES) * 48
    for audit_program in (0, 1):
        actual = sum(1 for r in records if r.get("record_type") == "policy_step" and r.get("program") == audit_program)
        if actual != expected_audit_steps:
            raise InvalidResourceError(f"audit step rows incomplete for program {audit_program}: {actual} != {expected_audit_steps}")
    validate_crpl_records(records)
    analysis = analyze_crpl(policy_rows, controller_rows, programs=VALIDATION_PROGRAMS, bootstrap_draws=20_000)
    metadata = {
        "record_type": "metadata",
        "protocol_version": PROTOCOL_VERSION,
        "research_only": True,
        "created_utc": created,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "validation_root_commitment": args.validation_root_commitment.lower(),
        "programs": VALIDATION_PROGRAMS,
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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = args.out_dir / f"mzib1_validation_{args.label}_evidence.jsonl.gz"
    analysis_path = args.out_dir / f"mzib1_validation_{args.label}_analysis.json"
    evidence_tmp = None
    analysis_tmp = None
    for path in (evidence_path, analysis_path):
        if path_or_dangling_symlink_exists(path):
            raise FileExistsError(f"refusing to overwrite validation artifact: {path}")

    _, evidence_compressed, evidence = serialize_crpl_evidence(records, metadata)
    evidence["path"] = str(evidence_path)
    serialization_wall = time.perf_counter() - started
    payload = {
        "event_type": "mzib1_official_validation_analysis",
        "research_only": True,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "wall_time_seconds_at_payload_serialization": serialization_wall,
        "resource_cap_enforcement": "unique temporary artifacts are serialized and closed, final wall/memory caps are checked, and only then artifacts are atomically hard-linked without overwrite into immutable final paths",
        "evidence": evidence,
        "policy_rows": len(policy_rows),
        "controller_rows": len(controller_rows),
        "analysis": analysis,
    }
    analysis_raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    analysis_compressed = gzip.compress(analysis_raw, compresslevel=9, mtime=0)
    bundle_and_sidecars_compressed = len(evidence_compressed) + len(analysis_compressed)
    if bundle_and_sidecars_compressed > EVIDENCE_CAP_BYTES:
        raise InvalidResourceError(f"compressed evidence plus analysis sidecar exceeds cap: {bundle_and_sidecars_compressed} > {EVIDENCE_CAP_BYTES}")

    try:
        evidence_tmp = unique_temporary_path(evidence_path)
        analysis_tmp = unique_temporary_path(analysis_path)
        evidence_tmp.write_bytes(evidence_compressed)
        analysis_tmp.write_bytes(analysis_raw)
        final_wall = time.perf_counter() - started
        final_memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        if final_wall > 3 * 60 * 60:
            raise InvalidResourceError("validation wall-clock cap exceeded after evidence serialization")
        if final_memory > 8 * 1024**3:
            raise InvalidResourceError("validation memory cap exceeded after evidence serialization")
        # Evidence first, then analysis; a losing same-label race cannot publish a
        # mismatched analysis sidecar.
        link_without_overwrite(evidence_tmp, evidence_path)
        link_without_overwrite(analysis_tmp, analysis_path)
    except Exception:
        for temp_path in (evidence_tmp, analysis_tmp):
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        raise
    for temp_path in (evidence_tmp, analysis_tmp):
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(json.dumps({"analysis": str(analysis_path), "evidence": evidence["path"], "decision": analysis["decisions"]["primary_learning_advantage"], "ceiling": analysis["decisions"]["ceiling_gap"], "bundle_and_sidecars_compressed_bytes": bundle_and_sidecars_compressed, "wall_time_seconds": final_wall}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
