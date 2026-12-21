#!/usr/bin/env python3
import os
os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def atomic_write_no_overwrite(path: Path, raw: bytes):
    if os.path.lexists(path):
        raise FileExistsError(str(path))
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

from marketzero.mzib5_xpt import (
    DEVELOPMENT_ROOT,
    TRAINING_ROOT,
    PREREGISTRATION_SHA256,
    PROTOCOL_VERSION,
    analyze_evidence,
    bytes_digest,
    canonical_json,
    read_evidence,
    replay_evidence,
    require_pinned_openblas,
    validate_evidence,
)

if __name__ == "__main__":
    require_pinned_openblas()
    training = Path("results/mzib5_xpt_training/mzib5_xpt_training_evidence.jsonl.gz")
    evidence = Path("results/mzib5_xpt_development/mzib5_xpt_development_evidence.jsonl.gz")
    training_rows = read_evidence(str(training))
    rows = read_evidence(str(evidence))
    validate_evidence(training_rows, "training")
    validate_evidence(rows, "development")
    training_replay = replay_evidence(TRAINING_ROOT, "training", str(training), workers=8)
    replay = replay_evidence(DEVELOPMENT_ROOT, "development", str(evidence), workers=8)
    exact = training_replay["exact"] and replay["episodes_exact"] and replay["controllers_exact"]
    analysis = analyze_evidence(str(evidence), "development")
    payload = {
        "event_type": "mzib5_xpt_development_seal",
        "research_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "training_evidence_path": str(training),
        "training_evidence_sha256": bytes_digest(training.read_bytes()),
        "training_evidence_bytes": training.stat().st_size,
        "training_replay_exact": training_replay["exact"],
        "training_replay_details": training_replay,
        "evidence_path": str(evidence),
        "evidence_sha256": bytes_digest(evidence.read_bytes()),
        "evidence_bytes": evidence.stat().st_size,
        "module_sha256": rows[0].get("module_sha256"),
        "replay_exact": exact,
        "replay_details": replay,
        "development_decision_descriptive": analysis["decision"],
        "development_primary_descriptive": analysis["primary"],
    }
    raw = (canonical_json(payload) + "\n").encode()
    out = Path("results/mzib5_xpt_development/mzib5_xpt_development_manifest.json")
    atomic_write_no_overwrite(out, raw)
    print({"manifest": str(out), "sha256": hashlib.sha256(raw).hexdigest(), "replay_exact": exact})
