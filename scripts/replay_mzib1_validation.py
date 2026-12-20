#!/usr/bin/env python3
"""Replay and verify an official MZIB-1 validation artifact pair."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from marketzero.mzib1 import analyze_crpl, canonical_digest, validate_crpl_records


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(evidence_path: str, analysis_path: str) -> int:
    ep = Path(evidence_path)
    ap = Path(analysis_path)
    compressed = ep.read_bytes()
    raw = gzip.decompress(compressed)
    lines = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    records = [row for row in lines if row.get("record_type") != "metadata"]
    metadata_rows = [row for row in lines if row.get("record_type") == "metadata"]
    if len(metadata_rows) != 1:
        raise AssertionError(f"expected exactly one metadata row, got {len(metadata_rows)}")
    validate_crpl_records(records)
    policy_rows = [row for row in records if row.get("record_type") == "policy_outcome"]
    controller_rows = [row for row in records if row.get("record_type") == "controller_step"]
    replayed = analyze_crpl(policy_rows, controller_rows, programs=64, bootstrap_draws=20_000)
    sidecar_raw = ap.read_bytes()
    payload = json.loads(sidecar_raw.decode("utf-8"))
    analysis = payload["analysis"]
    exact = replayed == analysis
    recorded_evidence = payload.get("evidence") or {}
    evidence_matches = (
        recorded_evidence.get("compressed_sha256") == sha256_bytes(compressed)
        and recorded_evidence.get("compressed_bytes") == len(compressed)
        and recorded_evidence.get("raw_sha256") == sha256_bytes(raw)
        and recorded_evidence.get("raw_bytes") == len(raw)
    )
    result = {
        "evidence_gzip_sha256": sha256_bytes(compressed),
        "evidence_compressed_bytes": len(compressed),
        "evidence_raw_sha256": sha256_bytes(raw),
        "evidence_raw_bytes": len(raw),
        "evidence_matches_sidecar_manifest": evidence_matches,
        "analysis_sha256": sha256_bytes(sidecar_raw),
        "analysis_bytes": len(sidecar_raw),
        "policy_rows": len(policy_rows),
        "controller_rows": len(controller_rows),
        "metadata_protocol": metadata_rows[0].get("protocol_version"),
        "validation_root_commitment": metadata_rows[0].get("validation_root_commitment"),
        "replay_exact": exact,
        "canonical_replay_digest": canonical_digest(replayed),
        "canonical_sidecar_analysis_digest": canonical_digest(analysis),
        "decision": analysis["decisions"]["primary_learning_advantage"],
        "ceiling": analysis["decisions"]["ceiling_gap"],
        "analysis_wall_time_seconds": payload.get("wall_time_seconds_at_payload_serialization"),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not exact:
        raise AssertionError("replayed analysis differs from sidecar analysis")
    if not evidence_matches:
        raise AssertionError("evidence bytes or hashes differ from sidecar manifest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
