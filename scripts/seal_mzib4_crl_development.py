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

from marketzero.mzib4_crl import (
    DEVELOPMENT_ROOT,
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
    evidence = Path("results/mzib4_crl_development/mzib4_crl_development_evidence.jsonl.gz")
    rows = read_evidence(str(evidence))
    validate_evidence(rows, "development")
    replay = replay_evidence(DEVELOPMENT_ROOT, "development", str(evidence), workers=8)
    exact = replay["episodes_exact"] and replay["controllers_exact"]
    analysis = analyze_evidence(str(evidence), "development")
    payload = {
        "event_type": "mzib4_crl_development_seal",
        "research_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_VERSION,
        "preregistration_sha256": PREREGISTRATION_SHA256,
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
    out = Path("results/mzib4_crl_development/mzib4_crl_development_manifest.json")
    atomic_write_no_overwrite(out, raw)
    print({"manifest": str(out), "sha256": hashlib.sha256(raw).hexdigest(), "replay_exact": exact})
