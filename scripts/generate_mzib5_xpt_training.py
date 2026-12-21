#!/usr/bin/env python3
import os
os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib5_xpt import TRAINING_ROOT, generate_training_evidence, pinned_openblas_ok, openblas_runtime_info

if __name__ == "__main__":
    if not pinned_openblas_ok():
        raise RuntimeError(f"OpenBLAS pin failed: {openblas_runtime_info()}")
    out = Path("results/mzib5_xpt_training/mzib5_xpt_training_evidence.jsonl.gz")
    print(generate_training_evidence(TRAINING_ROOT, str(out), workers=int(os.environ.get("MZIB5_WORKERS", "8"))))
