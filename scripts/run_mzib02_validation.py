"""Official MZIB-0.2 validation runner.

This script is intentionally unusable without an external private validation-root
file, its published commitment, and an explicit authorization flag. It must not
be run before the independent implementation audit and executable seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib02 import (
    PROTOCOL_VERSION,
    WORLD_FAMILIES,
    CellContext,
    InvalidResourceError,
    analyze_validation_rows,
    environment_metadata,
    episode_rows,
    make_integrity_record,
    provenance_metadata,
    run_cell,
    validate_records,
    write_evidence_bundle,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root-file", type=Path, required=True, help="outside-repo file containing exactly one private 256-bit hex root")
    parser.add_argument("--validation-root-commitment", required=True, help="published SHA256 of the validation_root_hex text")
    parser.add_argument("--validation-authorization-token", required=True, help="must equal OFFICIAL_VALIDATION_AUTHORIZED")
    parser.add_argument("--development-integrity-report", type=Path, required=True, help="passing frozen development integrity report")
    parser.add_argument("--development-integrity-report-sha256", required=True, help="published SHA256 of the development integrity report bytes")
    parser.add_argument("--out-dir", type=Path, default=Path("results/mzib02_validation"))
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
    if args.out_dir.resolve().is_relative_to(Path(__file__).resolve().parent.parent):
        # In-repo output is allowed, but the private root file itself must not be.
        pass
    if args.validation_root_file.resolve().is_relative_to(Path(__file__).resolve().parent.parent):
        raise PermissionError("private validation root file must live outside the repository")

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
        development_report.get("event_type") == "mzib02_development_integrity_report",
        development_report.get("all_integrity_checks_pass") is True,
        integrity_checks.get("deterministic_replay") is True,
        development_report.get("blocks") == 12,
        development_report.get("budget") == 48,
        development_report.get("validation_count") == 512,
        (development_report.get("environment") or {}).get("git_revision") == current_environment.get("git_revision"),
    ]
    if not all(integrity_requirements):
        raise PermissionError("official validation requires a passing complete development integrity report at the same source revision")

    started = time.perf_counter()
    created = utc_now()
    cells = []
    records = []
    for block in range(144):
        for family in WORLD_FAMILIES:
            cell = run_cell(CellContext(root_text, "validation", block, family), budget=48, validation_count=512, include_audit=True)
            validate_records(cell.records)
            cells.append(cell)
            records.extend(cell.records)
            elapsed = time.perf_counter() - started
            memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            if elapsed > 3 * 60 * 60:
                raise InvalidResourceError("validation wall-clock cap exceeded")
            if memory > 8 * 1024**3:
                raise InvalidResourceError("validation memory cap exceeded")
    integrity_record = make_integrity_record("validation", integrity_checks, "certified_development_integrity_report")
    integrity_record.update({
        "development_integrity_report_sha256": expected_report_sha,
        "development_integrity_source_revision": (development_report.get("environment") or {}).get("git_revision"),
    })
    records.append(integrity_record)
    validate_records(records)
    rows = episode_rows(cells)
    metadata = {
        **provenance_metadata({"validation_root_commitment": args.validation_root_commitment.lower()}),
        "record_type": "metadata",
        "protocol_version": PROTOCOL_VERSION,
        "research_only": True,
        "created_utc": created,
        "validation_root_commitment": args.validation_root_commitment.lower(),
        "blocks": 144,
        "budget": 48,
        "validation_count": 512,
        "environment": environment_metadata(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = args.out_dir / f"mzib02_validation_{args.label}_evidence.jsonl.gz"
    evidence = write_evidence_bundle(records, evidence_path, metadata, enforce_cap=True)
    analysis = analyze_validation_rows(rows, blocks=144, bootstrap_draws=20_000, integrity_passed=True)
    wall = time.perf_counter() - started
    payload = {
        "event_type": "mzib02_official_validation_analysis",
        "research_only": True,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "wall_time_seconds": wall,
        "evidence": evidence,
        "rows": len(rows),
        "analysis": analysis,
    }
    analysis_path = args.out_dir / f"mzib02_validation_{args.label}_analysis.json"
    if analysis_path.exists():
        raise FileExistsError(f"refusing to overwrite analysis: {analysis_path}")
    analysis_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"analysis": str(analysis_path), "evidence": evidence["path"], "decision": analysis["decisions"]["A_committee_efficacy"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
