#!/usr/bin/env python3
"""Generate and verify public development MZIB-3 evidence. Never use for validation."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib3_pg import (
    DEVELOPMENT_ROOT,
    analyze_evidence,
    bytes_digest,
    canonical_json,
    generate_evidence,
    replay_evidence,
    require_pinned_openblas,
)


def write_no_overwrite(path: Path, payload: dict) -> str:
    if os.path.lexists(path):
        raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    with os.fdopen(fd, "w") as fh:
        fh.write(canonical_json(payload) + "\n")
    os.link(tmp, path)
    os.unlink(tmp)
    return bytes_digest(path.read_bytes())


def main():
    require_pinned_openblas()
    outdir = Path("results/mzib3_pg")
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "development_evidence.jsonl.gz"
    result = generate_evidence(DEVELOPMENT_ROOT, "development", str(out), workers=8)
    replay = replay_evidence(DEVELOPMENT_ROOT, "development", str(out), workers=8)
    analysis = analyze_evidence(str(out), phase="development")
    analysis_sha = write_no_overwrite(outdir / "development_analysis.json", analysis)
    replay_sha = write_no_overwrite(outdir / "development_replay.json", replay)
    manifest = {
        "protocol_version": analysis["protocol_version"],
        "preregistration_sha256": analysis["preregistration_sha256"],
        "evidence_sha256": result["compressed_sha256"],
        "evidence_bytes": result["compressed_bytes"],
        "analysis_sha256": analysis_sha,
        "replay_sha256": replay_sha,
        "replay_exact": replay["exact"],
        "development_decision_not_confirmatory": analysis["decision"],
    }
    manifest_sha = write_no_overwrite(outdir / "development_manifest.json", manifest)
    print(json.dumps({"generation": result, "replay_exact": replay["exact"], "manifest_sha256": manifest_sha}, indent=2))


if __name__ == "__main__":
    main()
