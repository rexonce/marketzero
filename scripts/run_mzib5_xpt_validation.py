#!/usr/bin/env python3
"""Run official MZIB-5 validation once under the frozen protocol.

Requires an owner-only private root outside the repository, the published root
commitment, explicit authorization, and a passing public development seal.
Never prints or commits the private root.
"""
import argparse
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

os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib5_xpt import (
    EVIDENCE_CAP_BYTES,
    EPISODES_PER_PROGRAM,
    PREREGISTRATION_SHA256,
    PROTOCOL_VERSION,
    VALIDATION_PROGRAMS,
    WALL_CAP_SECONDS,
    TRAINING_ROOT,
    DEVELOPMENT_ROOT,
    analyze_evidence,
    bytes_digest,
    canonical_json,
    generate_controller_evidence,
    read_evidence,
    replay_evidence,
    require_pinned_openblas,
    validate_evidence,
)

REPO = Path(__file__).resolve().parent.parent
MEMORY_CAP_BYTES = 4 * 1024**3


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write_no_overwrite(path: Path, raw: bytes):
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite validation artifact: {path}")
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def publish_file_no_overwrite(source: Path, destination: Path):
    if os.path.lexists(destination):
        raise FileExistsError(f"refusing to overwrite validation artifact: {destination}")
    fd, tmp = tempfile.mkstemp(prefix=destination.name + ".", dir=str(destination.parent))
    try:
        with os.fdopen(fd, "wb") as out, open(source, "rb") as inp:
            while chunk := inp.read(1024 * 1024):
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, destination)
    finally:
        Path(tmp).unlink(missing_ok=True)


def check_caps(started):
    elapsed = time.perf_counter() - started
    memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    if elapsed > WALL_CAP_SECONDS:
        raise RuntimeError("validation wall-clock cap exceeded")
    if memory > MEMORY_CAP_BYTES:
        raise RuntimeError("validation memory cap exceeded")
    return elapsed, memory


def main():
    require_pinned_openblas()
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root-file", type=Path, required=True)
    parser.add_argument("--validation-root-commitment", required=True)
    parser.add_argument("--validation-authorization-token", required=True)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--development-manifest-sha256", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", default="results/mzib5_xpt_validation")
    args = parser.parse_args()

    if args.validation_authorization_token != "OFFICIAL_VALIDATION_AUTHORIZED":
        raise PermissionError("official validation token missing or incorrect")
    if not args.label.replace("_", "").replace("-", "").isalnum():
        raise ValueError("label must be alphanumeric plus '-' or '_'")
    out_dir = Path(args.out_dir)
    if out_dir.is_absolute() or ".." in out_dir.parts:
        raise ValueError("out-dir must be repository-relative without '..'")

    root_text = args.validation_root_file.read_text(encoding="utf-8").strip()
    if len(root_text) != 64 or any(ch not in "0123456789abcdef" for ch in root_text):
        raise ValueError("validation root must be exactly 64 lowercase hexadecimal characters")
    commitment = args.validation_root_commitment.lower()
    if hashlib.sha256(root_text.encode()).hexdigest() != commitment:
        raise PermissionError("validation root does not match published commitment")
    if args.validation_root_file.resolve().is_relative_to(REPO):
        raise PermissionError("private validation root file must live outside the repository")
    if stat.S_IMODE(args.validation_root_file.stat().st_mode) & 0o077:
        raise PermissionError("private validation root file must not be readable by group or others")

    manifest_raw = args.development_manifest.read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != args.development_manifest_sha256.lower():
        raise PermissionError("development manifest does not match its published digest")
    manifest = json.loads(manifest_raw.decode())
    if manifest.get("protocol_version") != PROTOCOL_VERSION or manifest.get("preregistration_sha256") != PREREGISTRATION_SHA256:
        raise PermissionError("development manifest protocol or preregistration mismatch")
    if manifest.get("replay_exact") is not True:
        raise PermissionError("development replay is not exact")

    dev_evidence = REPO / "results/mzib5_xpt_development/mzib5_xpt_development_evidence.jsonl.gz"
    training_evidence = REPO / "results/mzib5_xpt_training/mzib5_xpt_training_evidence.jsonl.gz"
    dev_raw = dev_evidence.read_bytes()
    if hashlib.sha256(dev_raw).hexdigest() != manifest.get("evidence_sha256"):
        raise PermissionError("development evidence digest mismatch")
    training_raw = training_evidence.read_bytes()
    if hashlib.sha256(training_raw).hexdigest() != manifest.get("training_evidence_sha256"):
        raise PermissionError("training evidence digest mismatch")
    training_rows = read_evidence(str(training_evidence))
    validate_evidence(training_rows, "training")
    train_openblas = training_rows[0].get("openblas", {})
    if train_openblas.get("architecture") != "Nehalem" or train_openblas.get("num_threads") != 1 or train_openblas.get("backend_count") != 1:
        raise PermissionError("training evidence was not generated under the pinned numerical backend")
    dev_rows = read_evidence(str(dev_evidence))
    openblas = dev_rows[0].get("openblas", {})
    if openblas.get("architecture") != "Nehalem" or openblas.get("num_threads") != 1 or openblas.get("backend_count") != 1:
        raise PermissionError("development evidence was not generated under the pinned numerical backend")
    frozen_module_sha = dev_rows[0].get("module_sha256")
    current_module_sha = bytes_digest((REPO / "marketzero/mzib5_xpt.py").read_bytes())
    if current_module_sha != frozen_module_sha:
        raise PermissionError("current MZIB-5 implementation differs from the frozen development seal")
    validate_evidence(dev_rows, "development")
    training_replay = replay_evidence(TRAINING_ROOT, "training", str(training_evidence), workers=8)
    if training_replay.get("exact") is not True:
        raise PermissionError("independent pre-validation training replay failed")
    dev_replay = replay_evidence(DEVELOPMENT_ROOT, "development", str(dev_evidence), workers=8)
    if dev_replay.get("episodes_exact") is not True or dev_replay.get("controllers_exact") is not True:
        raise PermissionError("independent pre-validation development replay failed")

    total_started = time.perf_counter()
    created = utc_now()
    evidence_rel = out_dir / f"mzib5_xpt_validation_{args.label}_evidence.jsonl.gz"
    evidence_path = REPO / evidence_rel
    analysis_path = evidence_path.parent / f"mzib5_xpt_validation_{args.label}_analysis.json"
    replay_path = evidence_path.parent / f"mzib5_xpt_validation_{args.label}_replay.json"
    manifest_path = evidence_path.parent / f"mzib5_xpt_validation_{args.label}_manifest.json"
    for path in (evidence_path, analysis_path, replay_path, manifest_path):
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite validation artifact: {path}")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mzib5-validation-workspace-") as tmpdir:
        workspace = Path(tmpdir)
        (workspace / evidence_rel.parent).mkdir(parents=True, exist_ok=True)
        old_cwd = Path.cwd()
        try:
            os.chdir(workspace)
            generation_started = time.perf_counter()
            generation = generate_controller_evidence(root_text, "validation", str(evidence_rel), str(training_evidence), workers=8)
            generation_wall, generation_memory = check_caps(generation_started)
            replay_started = time.perf_counter()
            replay = replay_evidence(root_text, "validation", str(evidence_rel), workers=8)
            if replay.get("episodes_exact") is not True or replay.get("controllers_exact") is not True:
                raise RuntimeError("official validation evidence did not replay exactly")
            analysis = analyze_evidence(str(evidence_rel), phase="validation")
            replay_wall = time.perf_counter() - replay_started
            replay_memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            final_wall, process_memory = check_caps(total_started)
            final_memory = max(generation_memory, replay_memory, process_memory)
            if final_memory > MEMORY_CAP_BYTES:
                raise RuntimeError("validation memory cap exceeded")
        finally:
            os.chdir(old_cwd)
        workspace_evidence = workspace / evidence_rel
        evidence_raw = workspace_evidence.read_bytes()
        if hashlib.sha256(evidence_raw).hexdigest() != generation["compressed_sha256"]:
            raise RuntimeError("serialized validation evidence digest changed before publication")
        publish_file_no_overwrite(workspace_evidence, evidence_path)

    replay_payload = dict(replay)
    replay_payload["research_only"] = True
    replay_payload["validation_root_commitment"] = commitment
    analysis_payload = {
        "event_type": "mzib5_xpt_official_validation_analysis",
        "research_only": True,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "validation_root_commitment": commitment,
        "analysis": analysis,
    }
    analysis_raw = (canonical_json(analysis_payload) + "\n").encode()
    replay_raw = (canonical_json(replay_payload) + "\n").encode()
    analysis_sha = hashlib.sha256(analysis_raw).hexdigest()
    replay_sha = hashlib.sha256(replay_raw).hexdigest()
    total_bytes = int(generation["compressed_bytes"]) + len(analysis_raw) + len(replay_raw)
    if total_bytes >= EVIDENCE_CAP_BYTES:
        raise RuntimeError("compressed evidence plus analysis sidecars exceeds cap")
    final_manifest = {
        "event_type": "mzib5_xpt_official_validation_manifest",
        "research_only": True,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "validation_root_commitment": commitment,
        "training_evidence_sha256": manifest.get("training_evidence_sha256"),
        "programs": VALIDATION_PROGRAMS,
        "episodes_per_program": EPISODES_PER_PROGRAM,
        "evidence_path": str(evidence_rel),
        "evidence_sha256": generation["compressed_sha256"],
        "evidence_bytes": generation["compressed_bytes"],
        "analysis_sha256": analysis_sha,
        "replay_sha256": replay_sha,
        "replay_exact": replay["episodes_exact"] and replay["controllers_exact"],
        "decision": analysis["decision"],
        "wall_time_seconds": final_wall,
        "generation_wall_time_seconds": generation_wall,
        "replay_wall_time_seconds": replay_wall,
        "max_rss_bytes": final_memory,
    }
    manifest_raw_out = (canonical_json(final_manifest) + "\n").encode()
    atomic_write_no_overwrite(analysis_path, analysis_raw)
    atomic_write_no_overwrite(replay_path, replay_raw)
    atomic_write_no_overwrite(manifest_path, manifest_raw_out)
    print(json.dumps({
        "decision": analysis["decision"],
        "evidence": str(evidence_rel),
        "analysis_sha256": analysis_sha,
        "replay_exact": final_manifest["replay_exact"],
        "wall_time_seconds": final_wall,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
