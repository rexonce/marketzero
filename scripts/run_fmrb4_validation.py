"""Run the official frozen FMRB-4 validation once a private root exists.

This script computes the blinded validation-cohort outcome matrix, replays all
frozen policies, evaluates preregistered contrasts, and writes hashable output
artifacts. It must not be run before implementation freeze and public root
commitment. It excludes the eight disclosed pre-commitment smoke-test episodes
from official evaluation, while leaving their complete-feedback rows in causal
memory exactly as they would have been available to a live research system.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketzero.fmrb4 import (
    BOOTSTRAP_REPLICATES,
    CONTAMINATED_VALIDATION_EPISODES,
    DEVELOPMENT_ASSETS,
    PROTOCOL_VERSION,
    VALIDATION_MONTHS,
    compute_feature_matrices,
    compute_outcome_matrix,
    evaluate_policies,
    exclude_contaminated_policy_rows,
    load_panel,
    oracle_diagnostics,
    root_commitment,
    sha256_file,
    simulate_policies,
    write_json_atomic,
)

DATA_DIR = Path("data/fmrb4_equities")
DEV_DIR = Path("data/equities")
MANIFEST = DATA_DIR / "manifest.json"
DEV_MANIFEST = DATA_DIR / "development_manifest.json"
RAW_CLOSE_MANIFEST = Path("data/fmrb4_rawclose/manifest.json")
RAW_CLOSE_PATH = Path("data/fmrb4_rawclose/raw_close.csv.gz")
OUTDIR = Path("artifacts/fmrb4_validation")
COMMITMENT_PATH = Path("docs/fmrb4_validation_root_commitment.json")
DESIGN = Path("data/fmrb4_design")

VALIDATION_ASSETS_SHA256 = "a897b21f50e559e14f5341b5d02e0b9813761a0e9f0a7c541850f4c1f496c8dc"
AUDIT_SHA256 = "47892f87fef54f6ff122aa70548eeea5ab9e6382a9feb16ba7e44e3de642d84b"
PROVENANCE_SHA256 = "2db37bcec9060ca8ff2250ee7bd7a9c1797b1818d124d9934d87828ee5daa095"
MANIFEST_SHA256 = "742620897327166ed7efb45f86177abd51fc234e399952366e5727c748ecd413"
DEV_MANIFEST_SHA256 = "986434ba7a918c0e4035ce9bfb61a4fc1a2f2a29d5d1cdd01a986e074d5196e2"
RAW_CLOSE_MANIFEST_SHA256 = "22f42d62f02079aa7b9c7066131562c1402734d6c1d79430066b357f88965114"
RAW_CLOSE_PAYLOAD_SHA256 = "e65632ce32b0473e5ccc2318b6cba0bb0bbca67b7be1e8b3524151b2efb592dd"
RAW_CLOSE_GZIP_SHA256 = "aa238f631aa65c0832b392cdeed77574771349aec5ccd18532af8302c91287dd"
EXPECTED_VALIDATION_ASSETS = 421
EXPECTED_EVALUATION_EPISODE_UPPER_BOUND = 421 * len(VALIDATION_MONTHS) - len(CONTAMINATED_VALIDATION_EPISODES)


def verify_output_paths_available(outdir: Path) -> None:
    evidence_files = [outdir / "outcome_matrix.csv", outdir / "policy_rows.csv", outdir / "evaluation.json"]
    scratch_files = [path.with_suffix(path.suffix + ".tmp") for path in evidence_files]
    existing = [str(path) for path in evidence_files + scratch_files if path.exists()]
    if existing:
        raise FileExistsError(
            "official validation evidence or incomplete-run scratch already exists and must not be overwritten: "
            + ", ".join(existing)
        )


def write_csv_lf_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = df.to_csv(index=False, lineterminator="\n").encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)


def acquire_output_lock(outdir: Path) -> tuple[int, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    lock_path = outdir / ".fmrb4_validation.lock"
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


def verify_design_hashes() -> list[str]:
    assets_path = DESIGN / "validation_assets.json"
    audit_path = DESIGN / "candidate_quality_audit.csv"
    provenance_path = DESIGN / "cohort_construction_provenance.json"
    if sha256_file(assets_path) != VALIDATION_ASSETS_SHA256:
        raise RuntimeError("frozen validation-assets hash mismatch")
    if sha256_file(audit_path) != AUDIT_SHA256:
        raise RuntimeError("frozen candidate-quality-audit hash mismatch")
    if sha256_file(provenance_path) != PROVENANCE_SHA256:
        raise RuntimeError("frozen cohort-provenance hash mismatch")
    assets = json.loads(assets_path.read_text())
    if len(assets) != EXPECTED_VALIDATION_ASSETS:
        raise RuntimeError("frozen validation-asset count mismatch")
    return list(assets)


def verify_raw_close_panel(validation_assets: list[str]) -> dict:
    if sha256_file(RAW_CLOSE_MANIFEST) != RAW_CLOSE_MANIFEST_SHA256:
        raise RuntimeError("raw-close manifest hash mismatch")
    if sha256_file(RAW_CLOSE_PATH) != RAW_CLOSE_GZIP_SHA256:
        raise RuntimeError("raw-close gzip hash mismatch")
    payload = gzip.open(RAW_CLOSE_PATH, "rb").read()
    if sha256(payload).hexdigest() != RAW_CLOSE_PAYLOAD_SHA256:
        raise RuntimeError("raw-close payload hash mismatch")
    manifest = json.loads(RAW_CLOSE_MANIFEST.read_text())
    if manifest.get("payload_sha256") != RAW_CLOSE_PAYLOAD_SHA256:
        raise RuntimeError("raw-close manifest payload digest mismatch")
    if manifest.get("gzip_sha256") != RAW_CLOSE_GZIP_SHA256:
        raise RuntimeError("raw-close manifest gzip digest mismatch")
    missing = sorted(set(validation_assets) - set(manifest.get("symbols", [])))
    if missing:
        raise RuntimeError(f"raw-close panel is missing validation assets: {missing[:5]}")
    return manifest


def verify_manifest(validation_assets: list[str]) -> tuple[dict, dict]:
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        raise RuntimeError("validation data manifest hash mismatch")
    if sha256_file(DEV_MANIFEST) != DEV_MANIFEST_SHA256:
        raise RuntimeError("development data manifest hash mismatch")
    manifest = json.loads(MANIFEST.read_text())
    dev_manifest = json.loads(DEV_MANIFEST.read_text())
    if manifest.get("protocol") != PROTOCOL_VERSION or dev_manifest.get("protocol") != PROTOCOL_VERSION:
        raise RuntimeError("data manifest protocol mismatch")
    if manifest.get("asset_count") != EXPECTED_VALIDATION_ASSETS or len(manifest.get("files", [])) != EXPECTED_VALIDATION_ASSETS:
        raise RuntimeError("validation manifest asset-count mismatch")
    if manifest.get("validation_assets_sha256") != VALIDATION_ASSETS_SHA256:
        raise RuntimeError("manifest validation-assets hash mismatch")
    if manifest.get("candidate_quality_audit_sha256") != AUDIT_SHA256:
        raise RuntimeError("manifest audit hash mismatch")
    if manifest.get("cohort_construction_provenance_sha256") != PROVENANCE_SHA256:
        raise RuntimeError("manifest provenance hash mismatch")
    entries = {entry["symbol"]: entry for entry in manifest["files"]}
    if sorted(entries) != sorted(validation_assets):
        raise RuntimeError("manifest symbols do not match frozen validation cohort")
    for sym in validation_assets:
        entry = entries[sym]
        path = DATA_DIR / entry["file"]
        if sha256_file(path) != entry["gzip_sha256"]:
            raise RuntimeError(f"validation gzip hash mismatch for {sym}")
        payload = gzip.open(path, "rb").read()
        if sha256(payload).hexdigest() != entry["payload_sha256"]:
            raise RuntimeError(f"validation payload hash mismatch for {sym}")
    dev_entries = dev_manifest.get("files", [])
    if dev_manifest.get("asset_count") != len(DEVELOPMENT_ASSETS) + 1 or len(dev_entries) != len(DEVELOPMENT_ASSETS) + 1:
        raise RuntimeError("development manifest asset-count mismatch")
    for entry in dev_entries:
        path = DEV_DIR / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"development data hash mismatch for {entry['symbol']}")
    return manifest, dev_manifest


def read_root(root_file: Path) -> bytes:
    raw_root = root_file.read_bytes()
    # Exactly 256 bits are required. Raw binary roots may begin or end with
    # whitespace bytes, so do not strip them. A hex encoding of the same 32
    # bytes is accepted only when it is exactly 64 hex characters.
    if len(raw_root) == 64:
        try:
            root = bytes.fromhex(raw_root.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            root = raw_root
    else:
        root = raw_root
    if len(root) != 32:
        raise ValueError("validation root must be exactly 32 bytes, or 64 hex characters encoding them")
    return root


def run(root_file: Path, jobs: int, outdir: Path = OUTDIR) -> dict:
    root = read_root(root_file)
    published_commitment = verify_published_root_commitment(root)
    validation_assets = verify_design_hashes()
    manifest, dev_manifest = verify_manifest(validation_assets)
    raw_close_manifest = verify_raw_close_panel(validation_assets)
    lock_fd, lock_path = acquire_output_lock(outdir)
    try:
        verify_output_paths_available(outdir)
        started = time.time()
        panel = load_panel(DATA_DIR, DEV_DIR, validation_assets, raw_close_path=RAW_CLOSE_PATH)
        features = compute_feature_matrices(panel)
        all_symbols = list(validation_assets) + [x for x in DEVELOPMENT_ASSETS if x not in validation_assets]
        months = [str(x) for x in pd.period_range("2019-01", "2026-11", freq="M")]
        outcomes = compute_outcome_matrix(panel, features, all_symbols, months, n_jobs=jobs)
        simulated_policy_rows = simulate_policies(outcomes, validation_assets, root)
        policy_rows = exclude_contaminated_policy_rows(simulated_policy_rows)
        evaluation = evaluate_policies(policy_rows, root, replicates=BOOTSTRAP_REPLICATES)
        elapsed = time.time() - started

        outcome_path = outdir / "outcome_matrix.csv"
        policy_path = outdir / "policy_rows.csv"
        write_csv_lf_atomic(outcomes, outcome_path)
        write_csv_lf_atomic(policy_rows, policy_path)
        oracle = oracle_diagnostics(outcomes, validation_assets)
        evaluated_keys = set(zip(policy_rows.asset.astype(str), policy_rows.month.astype(str)))
        evaluated_episode_count = len(evaluated_keys)
        meta = {
            "protocol": PROTOCOL_VERSION,
            "root_commitment_sha256": published_commitment,
            "manifest_sha256": sha256_file(MANIFEST),
            "development_manifest_sha256": sha256_file(DEV_MANIFEST),
            "raw_close_manifest_sha256": sha256_file(RAW_CLOSE_MANIFEST),
            "raw_close_payload_sha256": RAW_CLOSE_PAYLOAD_SHA256,
            "raw_close_gzip_sha256": RAW_CLOSE_GZIP_SHA256,
            "validation_assets_sha256": VALIDATION_ASSETS_SHA256,
            "candidate_quality_audit_sha256": AUDIT_SHA256,
            "cohort_construction_provenance_sha256": PROVENANCE_SHA256,
            "artifact_sha256": {
                "outcome_matrix_csv": sha256_file(outcome_path),
                "policy_rows_csv": sha256_file(policy_path),
            },
            "elapsed_seconds": elapsed,
            "symbols": all_symbols,
            "validation_assets": validation_assets,
            "raw_close_symbols": int(len(raw_close_manifest.get("symbols", []))),
            "validation_episode_upper_bound_after_quarantine": EXPECTED_EVALUATION_EPISODE_UPPER_BOUND,
            "evaluated_episode_count": evaluated_episode_count,
            "contaminated_excluded_episodes": sorted([list(x) for x in CONTAMINATED_VALIDATION_EPISODES]),
            "simulated_policy_rows": int(len(simulated_policy_rows)),
            "policy_rows": int(len(policy_rows)),
            "outcome_rows": int(len(outcomes)),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "evaluation": evaluation,
            "oracle_diagnostics": oracle,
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
