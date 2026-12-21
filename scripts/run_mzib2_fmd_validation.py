#!/usr/bin/env python3
"""Run the official MZIB-2 validation exactly once under the frozen protocol.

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib2_fmd import (
    PREREGISTRATION_SHA256,
    PROTOCOL_VERSION,
    VALIDATION_EPISODES,
    analyze_evidence,
    bytes_digest,
    canonical_json,
    generate_evidence,
    replay_evidence,
)

REPO = Path(__file__).resolve().parent.parent
EXPECTED_MODULE_SHA256 = "60e532ebbc2120ea80082f1996f32dab4430f5dea0d6d6fd75419c47a5a747d6"
WALL_CAP_SECONDS = 3 * 60 * 60
MEMORY_CAP_BYTES = 8 * 1024**3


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


def check_caps(started):
    elapsed = time.perf_counter() - started
    memory = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    if elapsed > WALL_CAP_SECONDS:
        raise RuntimeError("validation wall-clock cap exceeded")
    if memory > MEMORY_CAP_BYTES:
        raise RuntimeError("validation memory cap exceeded")
    return elapsed, memory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root-file", type=Path, required=True)
    parser.add_argument("--validation-root-commitment", required=True)
    parser.add_argument("--validation-authorization-token", required=True)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--development-manifest-sha256", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", default="results/mzib2_fmd_validation")
    args = parser.parse_args()

    if args.validation_authorization_token != "OFFICIAL_VALIDATION_AUTHORIZED":
        raise PermissionError("official validation token missing or incorrect")
    if not args.label.replace("_", "").replace("-", "").isalnum():
        raise ValueError("label must be alphanumeric plus '-' or '_'")

    root_text = args.validation_root_file.read_text(encoding="utf-8").strip()
    if len(root_text) != 64 or any(ch not in "0123456789abcdef" for ch in root_text):
        raise ValueError("validation root must be exactly 64 lowercase hexadecimal characters")
    commitment = args.validation_root_commitment.lower()
    if hashlib.sha256(root_text.encode("utf-8")).hexdigest() != commitment:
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
    module_raw = (REPO / "marketzero/mzib2_fmd.py").read_bytes()
    if hashlib.sha256(module_raw).hexdigest() != EXPECTED_MODULE_SHA256:
        raise PermissionError("MZIB-2 implementation digest differs from the frozen development seal")

    dev_evidence = REPO / "results/mzib2_fmd/development_evidence.jsonl.gz"
    dev_raw = dev_evidence.read_bytes()
    if hashlib.sha256(dev_raw).hexdigest() != manifest.get("evidence_sha256"):
        raise PermissionError("development evidence digest mismatch")
    dev_replay = replay_evidence("mzib2-fmd-development-root-v1", "development", str(dev_evidence), workers=8)
    if dev_replay.get("exact") is not True:
        raise PermissionError("independent pre-validation development replay failed")

    started = time.perf_counter()
    created = utc_now()
    out_dir = Path(args.out_dir)
    if out_dir.is_absolute() or ".." in out_dir.parts:
        raise ValueError("out-dir must be a repository-relative path without '..' so temporary evidence cannot collide with the final artifact")
    rel_evidence = out_dir / f"mzib2_fmd_validation_{args.label}_evidence.jsonl.gz"
    final_evidence = REPO / rel_evidence
    analysis_path = final_evidence.parent / f"mzib2_fmd_validation_{args.label}_analysis.json"
    replay_path = final_evidence.parent / f"mzib2_fmd_validation_{args.label}_replay.json"
    manifest_path = final_evidence.parent / f"mzib2_fmd_validation_{args.label}_manifest.json"
    for path in (final_evidence, analysis_path, replay_path, manifest_path):
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite validation artifact: {path}")
    final_evidence.parent.mkdir(parents=True, exist_ok=True)

    # Generate in a temporary workspace using the same repository-relative path string.
    # The evidence metadata therefore names its final immutable repository path, while the
    # compressed bytes are atomically hard-linked only after complete serialization.
    with tempfile.TemporaryDirectory(prefix="mzib2-validation-workspace-") as tmpdir:
        workspace = Path(tmpdir)
        work_evidence_relative = rel_evidence
        (workspace / work_evidence_relative.parent).mkdir(parents=True, exist_ok=True)
        old_cwd = Path.cwd()
        try:
            os.chdir(workspace)
            generation = generate_evidence(root_text, "validation", str(work_evidence_relative), workers=8)
            check_caps(started)
            replay = replay_evidence(root_text, "validation", str(work_evidence_relative), workers=8)
            if replay.get("exact") is not True:
                raise RuntimeError("official validation evidence did not replay exactly")
            analysis = analyze_evidence(str(work_evidence_relative), phase="validation")
            check_caps(started)
        finally:
            os.chdir(old_cwd)
        workspace_evidence = workspace / work_evidence_relative
        evidence_raw = workspace_evidence.read_bytes()
        if hashlib.sha256(evidence_raw).hexdigest() != generation["compressed_sha256"]:
            raise RuntimeError("serialized validation evidence digest changed before publication")
        os.link(workspace_evidence, final_evidence)

    final_wall, final_memory = check_caps(started)
    replay_payload = dict(replay)
    replay_payload["research_only"] = True
    replay_payload["validation_root_commitment"] = commitment
    analysis_payload = {
        "event_type": "mzib2_fmd_official_validation_analysis",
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
    final_manifest = {
        "event_type": "mzib2_fmd_official_validation_manifest",
        "research_only": True,
        "created_utc": created,
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "validation_root_commitment": commitment,
        "episodes": VALIDATION_EPISODES,
        "evidence_path": str(rel_evidence),
        "evidence_sha256": generation["compressed_sha256"],
        "evidence_bytes": generation["compressed_bytes"],
        "analysis_sha256": analysis_sha,
        "replay_sha256": replay_sha,
        "replay_exact": replay["exact"],
        "decision": analysis["decision"],
        "wall_time_seconds": final_wall,
        "max_rss_bytes": final_memory,
    }
    manifest_raw_out = (canonical_json(final_manifest) + "\n").encode()

    # Sidecars are written only after evidence exists, preserving evidence/analysis pairing.
    atomic_write_no_overwrite(analysis_path, analysis_raw)
    atomic_write_no_overwrite(replay_path, replay_raw)
    atomic_write_no_overwrite(manifest_path, manifest_raw_out)
    print(json.dumps({
        "decision": analysis["decision"],
        "evidence": str(rel_evidence),
        "analysis_sha256": analysis_sha,
        "replay_exact": replay["exact"],
        "wall_time_seconds": final_wall,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
