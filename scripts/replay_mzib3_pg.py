#!/usr/bin/env python3
"""Replay MZIB-3 evidence exactly.

Usage: replay_mzib3_pg.py EVIDENCE_GZ PHASE ROOT_FILE
ROOT_FILE is read locally and never printed. Use the public development root file
or the private validation root outside the repository.
"""
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib3_pg import bytes_digest, read_evidence, replay_evidence, analyze_evidence, canonical_json, require_pinned_openblas


def main():
    require_pinned_openblas()
    if len(sys.argv) != 4:
        raise SystemExit("usage: replay_mzib3_pg.py EVIDENCE_GZ PHASE ROOT_FILE")
    evidence, phase, root_file = sys.argv[1:]
    root = Path(root_file).read_text().strip()
    replay = replay_evidence(root, phase, evidence, workers=8)
    if not replay["exact"]:
        raise SystemExit(json.dumps(replay, indent=2))
    analysis = analyze_evidence(evidence, phase=phase)
    evidence_path = Path(evidence)
    sidecar_sha256 = None
    sidecar_matches = None
    if evidence_path.name.endswith("_evidence.jsonl.gz"):
        sidecar = evidence_path.with_name(evidence_path.name[: -len("_evidence.jsonl.gz")] + "_analysis.json")
        if sidecar.exists():
            sidecar_raw = sidecar.read_bytes()
            sidecar_obj = json.loads(sidecar_raw.decode())
            sidecar_analysis = sidecar_obj.get("analysis") if isinstance(sidecar_obj, dict) and "analysis" in sidecar_obj else sidecar_obj
            sidecar_matches = canonical_json(sidecar_analysis) == canonical_json(analysis)
            sidecar_sha256 = bytes_digest(sidecar_raw)
    payload = {
        "replay_exact": True,
        "replay_digest": replay["replay_digest"],
        "evidence_sha256": bytes_digest(evidence_path.read_bytes()),
        "analysis_result_sha256": bytes_digest((canonical_json(analysis) + "\n").encode()),
        "analysis_sidecar_sha256": sidecar_sha256,
        "analysis_matches_sidecar": sidecar_matches,
        "decision": analysis["decision"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
