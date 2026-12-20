#!/usr/bin/env python3
"""Replay MZIB-2 evidence exactly.

Usage: replay_mzib2_fmd.py EVIDENCE_GZ PHASE ROOT_FILE
ROOT_FILE is read locally and never printed. Use the public development root file
or the private validation root outside the repository.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib2_fmd import bytes_digest, read_evidence, replay_evidence, analyze_evidence, canonical_json


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: replay_mzib2_fmd.py EVIDENCE_GZ PHASE ROOT_FILE")
    evidence, phase, root_file = sys.argv[1:]
    root = Path(root_file).read_text().strip()
    replay = replay_evidence(root, phase, evidence, workers=8)
    if not replay["exact"]:
        raise SystemExit(json.dumps(replay, indent=2))
    analysis = analyze_evidence(evidence, phase=phase)
    payload = {
        "replay_exact": True,
        "replay_digest": replay["replay_digest"],
        "evidence_sha256": bytes_digest(Path(evidence).read_bytes()),
        "analysis_sha256": bytes_digest((canonical_json(analysis) + "\n").encode()),
        "decision": analysis["decision"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
