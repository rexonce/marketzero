"""Build/verify the frozen FMRB-4 compressed equity validation-data cache.

This copies already downloaded public Yahoo daily bars into deterministic gzip files
and writes hash manifests. It performs no reward, outcome, or validation-policy
computation.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/home/ubuntu/.cache/sp500_equity_daily_2018")
OUT = ROOT / "data" / "fmrb4_equities"
DESIGN = ROOT / "data" / "fmrb4_design"
DEV_DIR = ROOT / "data" / "equities"
PROTOCOL = "FMRB4-CONTRAST-SEL-v1.0"
VALIDATION_ASSETS_SHA256 = "a897b21f50e559e14f5341b5d02e0b9813761a0e9f0a7c541850f4c1f496c8dc"
AUDIT_SHA256 = "47892f87fef54f6ff122aa70548eeea5ab9e6382a9feb16ba7e44e3de642d84b"
PROVENANCE_SHA256 = "2db37bcec9060ca8ff2250ee7bd7a9c1797b1818d124d9934d87828ee5daa095"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketzero.fmrb4 import DEVELOPMENT_ASSETS as _MODULE_DEVELOPMENT_ASSETS

DEVELOPMENT_ASSETS = list(_MODULE_DEVELOPMENT_ASSETS) + ["SPY"]


def sha256_bytes(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def source_path(symbol: str) -> Path:
    candidates = [CACHE / (symbol.lower() + "_1d.csv"), CACHE / (symbol.lower().replace("-", "_") + "_1d.csv")]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(symbol)


def write_gzip_deterministic(path: Path, payload: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
            gz.write(payload)
    tmp.replace(path)


def write_json_lf_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    tmp.replace(path)


def validate_schema(df: pd.DataFrame, symbol: str) -> None:
    required = ["date", "open", "high", "low", "close", "volume"]
    if list(df.columns) != required:
        raise ValueError(f"{symbol}: unexpected schema {df.columns}")
    if len(df) == 0:
        raise ValueError(f"{symbol}: empty")


def _build_impl(force_rebuild: bool = False) -> None:
    canonical_exists = (OUT / "manifest.json").exists() or (OUT.exists() and any(OUT.glob("*_1d.csv.gz")))
    if canonical_exists and not force_rebuild:
        raise FileExistsError(
            "canonical FMRB-4 dataset already exists; refusing to overwrite immutable evidence. "
            "Use --force-rebuild only after explicit provenance review."
        )
    assets_path = DESIGN / "validation_assets.json"
    audit_path = DESIGN / "candidate_quality_audit.csv"
    provenance_path = DESIGN / "cohort_construction_provenance.json"
    if sha256_file(assets_path) != VALIDATION_ASSETS_SHA256:
        raise RuntimeError("frozen validation-assets hash mismatch")
    if sha256_file(audit_path) != AUDIT_SHA256:
        raise RuntimeError("frozen candidate-quality-audit hash mismatch")
    if sha256_file(provenance_path) != PROVENANCE_SHA256:
        raise RuntimeError("frozen cohort-provenance hash mismatch")

    assets = json.loads(assets_path.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sym in assets:
        src = source_path(sym)
        payload = src.read_bytes()
        df = pd.read_csv(src)
        validate_schema(df, sym)
        dst = OUT / (sym.lower().replace("-", "_") + "_1d.csv.gz")
        write_gzip_deterministic(dst, payload)
        rows.append({
            "symbol": sym,
            "file": dst.name,
            "rows": int(len(df)),
            "first_date": str(df.date.iloc[0]),
            "last_date": str(df.date.iloc[-1]),
            "payload_sha256": sha256_bytes(payload),
            "gzip_sha256": sha256_file(dst),
        })
    manifest = {
        "format": "fmrb4-equity-csv-gzip-v1",
        "protocol": PROTOCOL,
        "asset_count": len(rows),
        "validation_assets_sha256": VALIDATION_ASSETS_SHA256,
        "candidate_quality_audit_sha256": AUDIT_SHA256,
        "cohort_construction_provenance_sha256": PROVENANCE_SHA256,
        "files": rows,
    }
    write_json_lf_atomic(OUT / "manifest.json", manifest)

    dev_rows = []
    for sym in DEVELOPMENT_ASSETS:
        path = DEV_DIR / (sym.lower() + "_1d.csv")
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        validate_schema(df, sym)
        dev_rows.append({
            "symbol": sym,
            "file": path.name,
            "rows": int(len(df)),
            "first_date": str(df.date.iloc[0]),
            "last_date": str(df.date.iloc[-1]),
            "sha256": sha256_file(path),
        })
    dev_manifest = {
        "format": "fmrb4-development-equity-csv-v1",
        "protocol": PROTOCOL,
        "asset_count": len(dev_rows),
        "files": dev_rows,
    }
    write_json_lf_atomic(OUT / "development_manifest.json", dev_manifest)
    print("assets", len(rows), "manifest_sha256", sha256_file(OUT / "manifest.json"))
    print("development_assets", len(dev_rows), "development_manifest_sha256", sha256_file(OUT / "development_manifest.json"))


def build(force_rebuild: bool = False) -> None:
    lock_path = ROOT / "data" / ".fmrb4_build.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(
            f"FMRB-4 dataset build lock already exists: {lock_path}; another build may be active, "
            "or a crashed build requires manual provenance review"
        ) from exc
    try:
        os.write(lock_fd, f"pid={os.getpid()}\n".encode())
        _build_impl(force_rebuild)
    finally:
        os.close(lock_fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()
    build(args.force_rebuild)


if __name__ == "__main__":
    main()
