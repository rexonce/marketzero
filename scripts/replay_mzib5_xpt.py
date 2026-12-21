#!/usr/bin/env python3
import os
os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib5_xpt import canonical_digest, replay_evidence, pinned_openblas_ok, openblas_runtime_info

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", help="public training/development root only; validation requires --root-file")
    p.add_argument("phase", choices=["training", "development", "validation"])
    p.add_argument("evidence")
    p.add_argument("--root-file", type=Path, help="owner-only validation root file; never printed")
    p.add_argument("--analysis", type=Path, help="optional published official analysis artifact to verify")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if not pinned_openblas_ok():
        raise RuntimeError(f"OpenBLAS pin failed: {openblas_runtime_info()}")
    if args.root_file is not None and args.root is not None:
        raise ValueError("pass either a positional public root or --root-file, not both")
    if args.root_file is not None:
        if args.phase == "validation" and args.root_file.stat().st_mode & 0o077:
            raise PermissionError("validation root file must not be readable by group or others")
        root = args.root_file.read_text(encoding="utf-8").strip()
    elif args.root is not None:
        if args.phase == "validation":
            raise PermissionError("validation replay must use --root-file so the private root is not exposed in process arguments")
        root = args.root
    else:
        raise ValueError("root or --root-file is required")
    result = replay_evidence(root, args.phase, args.evidence, args.workers)
    analysis_exact = None
    if args.analysis is not None:
        payload = json.loads(args.analysis.read_text(encoding="utf-8"))
        published = payload.get("analysis", payload)
        analysis_exact = canonical_digest(published) == result.get("analysis_sha256")
        result["analysis_exact"] = analysis_exact
    print(result)
    if result.get("exact") is False or result.get("decision") == "INVALID" or analysis_exact is False:
        raise SystemExit(2)
