"""Official MZIB-0.2 validation runner.

This script is intentionally unusable without an external private validation-root
file, its published commitment, and an explicit authorization flag. It must not
be run before the independent implementation audit and executable seal.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib02 import (
    EVIDENCE_CAP_BYTES,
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
    serialize_evidence_bundle,
    validate_records,
)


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
        (development_report.get("environment") or {}).get("source_file_sha256") == current_environment.get("source_file_sha256"),
        python_release((development_report.get("environment") or {}).get("python_version")) == python_release(current_environment.get("python_version")),
        (development_report.get("environment") or {}).get("numpy_version") == current_environment.get("numpy_version"),
        (development_report.get("environment") or {}).get("scipy_version") == current_environment.get("scipy_version"),
    ]
    if not all(integrity_requirements):
        raise PermissionError("official validation requires a passing complete development integrity report at the same source-file digests and frozen numerical environment")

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
    analysis_path = args.out_dir / f"mzib02_validation_{args.label}_analysis.json"
    evidence_tmp = None
    analysis_tmp = None
    for path in (evidence_path, analysis_path):
        if path_or_dangling_symlink_exists(path):
            raise FileExistsError(f"refusing to overwrite validation artifact: {path}")

    _, evidence_compressed, evidence = serialize_evidence_bundle(records, metadata)
    evidence["path"] = str(evidence_path)
    analysis = analyze_validation_rows(rows, blocks=144, bootstrap_draws=20_000, integrity_passed=True)
    serialization_wall = time.perf_counter() - started
    payload = {
        "event_type": "mzib02_official_validation_analysis",
        "research_only": True,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "wall_time_seconds_at_payload_serialization": serialization_wall,
        "resource_cap_enforcement": "unique temporary artifacts are serialized and closed, final wall/memory caps are checked, and only then artifacts are atomically hard-linked without overwrite into immutable final paths",
        "evidence": evidence,
        "rows": len(rows),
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
        # Evidence is published first with a no-overwrite hard link. In a same-label
        # race only one run can win this link, and the losing run aborts before it
        # can publish a mismatched analysis sidecar.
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
    print(json.dumps({"analysis": str(analysis_path), "evidence": evidence["path"], "decision": analysis["decisions"]["A_committee_efficacy"], "bundle_and_sidecars_compressed_bytes": bundle_and_sidecars_compressed, "wall_time_seconds": final_wall}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
