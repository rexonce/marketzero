#!/usr/bin/env python3
import os
os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib4_crl import replay_evidence, pinned_openblas_ok, openblas_runtime_info

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("phase", choices=["development", "validation"])
    p.add_argument("evidence")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if not pinned_openblas_ok():
        raise RuntimeError(f"OpenBLAS pin failed: {openblas_runtime_info()}")
    print(replay_evidence(args.root, args.phase, args.evidence, args.workers))
