"""Run the causal Omega validation benchmark across cached crypto CSVs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.hierarchy import build_hierarchy
from marketzero.omega import walk_forward


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_sha(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def existing_hashes(path: Path) -> set[str]:
    hashes = set()
    if not path.exists():
        return hashes
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("run_sha256"):
                hashes.add(str(row["run_sha256"]))
    return hashes


def run_symbol(csv_path: Path, base: str, as_of: str, horizons: list[int], folds: int, levels: tuple[str, ...] | None, csv_bytes: bytes) -> dict:
    input_sha256 = sha256_bytes(csv_bytes)
    bars = pd.read_csv(io.BytesIO(csv_bytes), index_col="date", parse_dates=["date"])
    features, close = build_hierarchy(bars, "crypto", base, as_of, levels=levels)
    experiments = []
    prediction_rows = 0
    for horizon in horizons:
        predictions, result = walk_forward(features, close, base, horizon, folds=folds)
        prediction_rows += len(predictions)
        experiments.append(result)
    return {
        "status": "completed",
        "input_sha256": input_sha256,
        "grid_rows": int(len(close)),
        "missing_slots": int(close.isna().sum()),
        "first_close": close.index[0].isoformat(),
        "last_close": close.index[-1].isoformat(),
        "feature_count": int(len(features.columns)),
        "prediction_rows": int(prediction_rows),
        "experiments": experiments,
    }


def build_run(paths: list[Path], base: str, as_of: str, horizons: list[int], folds: int, levels: tuple[str, ...] | None) -> dict:
    started = time.time()
    results = {}
    input_payloads = {}
    for path in paths:
        symbol = path.name.split("_", 1)[0].upper()
        input_sha256 = None
        try:
            csv_bytes = path.read_bytes()
            input_sha256 = sha256_bytes(csv_bytes)
            input_payloads[symbol] = input_sha256
            results[symbol] = run_symbol(path, base, as_of, horizons, folds, levels, csv_bytes)
        except Exception as exc:
            results[symbol] = {"status": "error", "error_type": type(exc).__name__, "error": str(exc), "input_sha256": input_sha256}
    package_root = Path(__file__).resolve().parent.parent / "marketzero"
    fingerprint = {
        "event_type": "omega_crypto_benchmark_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "market": "crypto",
        "base": base,
        "as_of": as_of,
        "horizons": list(horizons),
        "folds": int(folds),
        "levels": list(levels) if levels is not None else None,
        "inputs": input_payloads,
        "source_sha256": {
            "run_omega_crypto_benchmark.py": sha256_file(Path(__file__).resolve()),
            "omega.py": sha256_file(package_root / "omega.py"),
            "hierarchy.py": sha256_file(package_root / "hierarchy.py"),
        },
        "results": results,
        "versions": {module.__name__: module.__version__ for module in (np, pd, sklearn, exchange_calendars)},
        "validation_caveats": [
            "static cached CSV universe; not a point-in-time listing universe",
            "direction-probability validation only; no execution cost, depth, funding, or capacity",
            "a better Brier score is necessary but not sufficient for trading activation",
        ],
    }
    row = dict(fingerprint)
    row["run_sha256"] = canonical_sha(fingerprint)
    row["generated_ms"] = int(time.time() * 1000)
    row["generated_utc"] = iso_ms(row["generated_ms"])
    row["runtime_seconds"] = float(time.time() - started)
    row["completed_symbols"] = sum(1 for item in results.values() if item.get("status") == "completed")
    row["error_symbols"] = sum(1 for item in results.values() if item.get("status") == "error")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/crypto"))
    parser.add_argument("--base", default="4h")
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[6])
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--levels", nargs="*", default=None)
    parser.add_argument("--symbols", nargs="*", default=None, help="optional uppercase symbols such as BTCUSDT ETHUSDT")
    parser.add_argument("--max-symbols", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/omega_crypto_benchmark.jsonl"))
    parser.add_argument("--append-duplicate", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.data_dir.glob(f"*_{args.base}.csv"))
    if args.symbols:
        wanted = {symbol.upper() for symbol in args.symbols}
        paths = [path for path in paths if path.name.split("_", 1)[0].upper() in wanted]
    if args.max_symbols is not None:
        paths = paths[: args.max_symbols]
    if not paths:
        raise ValueError("no matching cached crypto CSVs")
    levels = tuple(args.levels) if args.levels is not None else None
    row = build_run(paths, args.base, args.as_of, list(args.horizons), int(args.folds), levels)
    if row["run_sha256"] in existing_hashes(args.output) and not args.append_duplicate:
        row = {"appended": False, "run_sha256": row["run_sha256"], "reason": "identical run already archived", "completed_symbols": row["completed_symbols"], "error_symbols": row["error_symbols"]}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a+b") as handle:
            handle.seek(0, 2)
            if handle.tell() > 0:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
            handle.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        row = {"appended": True, "run_sha256": row["run_sha256"], "completed_symbols": row["completed_symbols"], "error_symbols": row["error_symbols"], "runtime_seconds": row["runtime_seconds"]}
    print(json.dumps(row, sort_keys=True, allow_nan=False))
    return 0 if int(row.get("completed_symbols") or 0) > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
