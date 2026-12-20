#!/usr/bin/env python3
import os
os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib4_crl import DEVELOPMENT_ROOT, generate_evidence, pinned_openblas_ok, openblas_runtime_info

if __name__ == "__main__":
    if not pinned_openblas_ok():
        raise RuntimeError(f"OpenBLAS pin failed: {openblas_runtime_info()}")
    out = Path("results/mzib4_crl_development/mzib4_crl_development_evidence.jsonl.gz")
    print(generate_evidence(DEVELOPMENT_ROOT, "development", str(out), workers=int(os.environ.get("MZIB4_WORKERS", "8"))))
