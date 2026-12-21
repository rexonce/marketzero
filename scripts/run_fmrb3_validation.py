"""Run the official frozen FMRB-3 validation once a private root exists.

This script computes the blinded validation-cohort outcome matrix, replays all
frozen policies, evaluates preregistered contrasts, and writes hashable output
artifacts. It must not be run before the implementation freeze and public root
commitment checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from marketzero.fmrb3 import (
    BOOTSTRAP_REPLICATES,
    CANDIDATE_AUDIT_SHA256,
    ENTRY_MAP_SHA256,
    LISTING_SCAN_SHA256,
    DEVELOPMENT_ASSETS,
    PROTOCOL_VERSION,
    compute_outcome_matrix,
    evaluate_policies,
    oracle_diagnostics,
    load_panel,
    root_commitment,
    sha256_file,
    simulate_policies,
    write_json_atomic,
    VALIDATION_ENTRY_MONTHS,
    VALIDATION_MONTHS,
)

DATA_DIR = Path("data/fmrb3_crypto")
MANIFEST = Path("data/fmrb3_data_manifest.json")
OUTDIR = Path("artifacts/fmrb3_validation")
COMMITMENT_PATH = Path("docs/fmrb3_validation_root_commitment.json")




def acquire_output_lock(outdir: Path) -> tuple[int, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    lock_path = outdir / ".fmrb3_validation.lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(
            f"validation output lock already exists: {lock_path}; another run may be active, "
            "or a crashed run requires manual provenance review"
        ) from exc
    os.write(fd, f"pid={os.getpid()}\n".encode())
    return fd, lock_path


def release_output_lock(fd: int, lock_path: Path) -> None:
    os.close(fd)
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def verify_published_root_commitment(root: bytes, commitment_path: Path = COMMITMENT_PATH) -> str:
    if not commitment_path.exists():
        raise RuntimeError(
            f"published validation-root commitment is missing: {commitment_path}; "
            "official validation cannot run before the public commitment checkpoint"
        )
    commitment = json.loads(commitment_path.read_text())
    if commitment.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("validation-root commitment protocol mismatch")
    expected = commitment.get("validation_root_commitment_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise RuntimeError("validation-root commitment lacks a SHA256 digest")
    actual = root_commitment(root)
    if actual != expected.lower():
        raise RuntimeError("supplied validation root does not match the published root commitment")
    return actual


def verify_manifest() -> tuple[dict, list[str]]:
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("protocol") != PROTOCOL_VERSION:
        raise RuntimeError(f"manifest protocol mismatch: {manifest.get('protocol')} != {PROTOCOL_VERSION}")
    validation_assets = list(manifest["included_validation_assets"])
    audit_path = Path("data/fmrb3_design/candidate_universe_audit.csv")
    if sha256_file(audit_path) != CANDIDATE_AUDIT_SHA256:
        raise RuntimeError("frozen candidate-universe audit hash mismatch")
    if manifest.get("candidate_audit_sha256") != CANDIDATE_AUDIT_SHA256:
        raise RuntimeError("manifest candidate-audit hash mismatch")
    if sha256_file(Path("data/fmrb3_design/binance_usdt_listing_scan_20261221.json")) != LISTING_SCAN_SHA256:
        raise RuntimeError("frozen listing-scan hash mismatch")
    entry_map_path = Path("data/fmrb3_design/validation_entry_months.json")
    if sha256_file(entry_map_path) != ENTRY_MAP_SHA256:
        raise RuntimeError("frozen validation-entry-map hash mismatch")
    expected_entries = {sym: VALIDATION_ENTRY_MONTHS[sym] for sym in validation_assets}
    if json.loads(entry_map_path.read_text()) != expected_entries:
        raise RuntimeError("frozen validation-entry-map content mismatch")
    if manifest.get("validation_entry_months") != expected_entries:
        raise RuntimeError("manifest validation-entry months do not match the frozen implementation cohort")
    episode_count = sum(
        len([month for month in VALIDATION_MONTHS if month >= pd.Period(VALIDATION_ENTRY_MONTHS[sym], freq="M")])
        for sym in validation_assets
    )
    if len(validation_assets) != 98 or episode_count != 2248:
        raise RuntimeError(f"frozen validation cohort mismatch: {len(validation_assets)} assets / {episode_count} episodes")
    symbols = list(DEVELOPMENT_ASSETS) + validation_assets
    for sym in symbols:
        entry = manifest["files"].get(sym)
        if not entry:
            raise RuntimeError(f"manifest lacks file entry for {sym}")
        path = DATA_DIR / f"{sym.lower()}_4h.csv"
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise RuntimeError(f"data hash mismatch for {sym}")
    return manifest, symbols


def run(root_file: Path, jobs: int, outdir: Path = OUTDIR) -> dict:
    raw_root = root_file.read_bytes()
    # The frozen protocol uses exactly 256 bits. Raw binary roots may begin or
    # end with whitespace bytes, so do not strip them. A hex encoding of the
    # same 32 bytes is accepted only when it is exactly 64 hex characters.
    if len(raw_root) == 64:
        try:
            root = bytes.fromhex(raw_root.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            root = raw_root
    else:
        root = raw_root
    if len(root) != 32:
        raise ValueError("validation root must be exactly 32 bytes, or 64 hex characters encoding them")
    published_commitment = verify_published_root_commitment(root)
    manifest, symbols = verify_manifest()
    lock_fd, lock_path = acquire_output_lock(outdir)
    try:
        evidence_files = [outdir / "outcome_matrix.csv", outdir / "policy_rows.csv", outdir / "evaluation.json"]
        existing = [str(path) for path in evidence_files if path.exists()]
        if existing:
            raise FileExistsError(
                "official validation evidence already exists and must not be overwritten: " + ", ".join(existing)
            )
        started = time.time()
        panel = load_panel(DATA_DIR, symbols)
        validation_assets = list(manifest["included_validation_assets"])
        outcomes = compute_outcome_matrix(panel, symbols, n_jobs=jobs)
        policy_rows = simulate_policies(outcomes, validation_assets, root)
        evaluation = evaluate_policies(policy_rows, root, replicates=BOOTSTRAP_REPLICATES)
        elapsed = time.time() - started

        outcome_path = outdir / "outcome_matrix.csv"
        policy_path = outdir / "policy_rows.csv"
        outcomes.to_csv(outcome_path, index=False, lineterminator="\n")
        policy_rows.to_csv(policy_path, index=False, lineterminator="\n")
        meta = {
            "protocol": PROTOCOL_VERSION,
            "root_commitment_sha256": published_commitment,
            "manifest_sha256": sha256_file(MANIFEST),
            "candidate_audit_sha256": CANDIDATE_AUDIT_SHA256,
            "listing_scan_sha256": LISTING_SCAN_SHA256,
            "entry_map_sha256": ENTRY_MAP_SHA256,
            "artifact_sha256": {
                "outcome_matrix_csv": sha256_file(outcome_path),
                "policy_rows_csv": sha256_file(policy_path),
            },
            "elapsed_seconds": elapsed,
            "symbols": symbols,
            "validation_assets": validation_assets,
            "validation_episode_count": 2248,
            "outcome_rows": int(len(outcomes)),
            "policy_rows": int(len(policy_rows)),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "evaluation": evaluation,
            "oracle_diagnostics": oracle_diagnostics(outcomes, validation_assets),
        }
        write_json_atomic(outdir / "evaluation.json", meta)
        return meta
    finally:
        release_output_lock(lock_fd, lock_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-file", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    args = ap.parse_args()
    meta = run(args.root_file, args.jobs, args.outdir)
    print(json.dumps({
        "decision": meta["evaluation"]["decision"],
        "elapsed_seconds": meta["elapsed_seconds"],
        "outdir": str(args.outdir),
    }, indent=2))


if __name__ == "__main__":
    main()
