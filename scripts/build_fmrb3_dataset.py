"""Build the immutable FMRB-3 canonical 4h dataset and quality manifest.

This script only acquires/truncates raw OHLCV files and audits deterministic
coverage rules. It does not compute prediction outcomes, factor performance,
context-model performance, or any validation result.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from marketzero.fmrb3 import (
    CANDIDATE_AUDIT_SHA256,
    LISTING_SCAN_SHA256,
    DEVELOPMENT_ASSETS,
    GRID_END,
    GRID_START,
    QUALITY_END,
    PROTOCOL_VERSION,
    QUALITY_START,
    VALIDATION_CANDIDATES,
    audit_candidate_quality,
    cache_name,
    read_symbol_csv,
    sha256_file,
    write_json_atomic,
)
from marketzero.intraday import load_intraday

SOURCE_CACHE = Path("data/crypto")
OUT_DIR = Path("data/fmrb3_crypto")
MANIFEST_PATH = Path("data/fmrb3_data_manifest.json")


def download_candidate(symbol: str, tmp_dir: Path) -> tuple[str, str, float]:
    st = time.time()
    path = tmp_dir / cache_name(symbol)
    # Sparse mode preserves real archive gaps instead of aborting or inventing
    # long flat-price backfill; audit_candidate_quality is the deterministic
    # inclusion rule that decides whether those gaps are acceptable.
    df, source = load_intraday(
        symbol, "4h", QUALITY_START, path, use_proxy=False, progress=False, allow_sparse=True,
    )
    if len(df) == 0:
        raise RuntimeError(f"{symbol}: no rows")
    return symbol, str(path), time.time() - st


def truncate_write(src: Path, dst: Path) -> tuple[int, str, str]:
    df = read_symbol_csv(src)
    df = df[(df.index >= pd.Timestamp(GRID_START)) & (df.index < pd.Timestamp(GRID_END))]
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Hash canonical CSV bytes in the same LF representation enforced by
    # .gitattributes, independent of the host operating system.
    df.to_csv(dst, lineterminator="\n")
    return len(df), str(df.index[0]), str(df.index[-1])


def _secure_default_cache() -> Path:
    # A user-owned cache avoids the shared-host /tmp symlink/tamper problem.
    path = Path.home() / ".cache" / "fmrb3_download_cache"
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
        if path.stat().st_uid != os.getuid():
            raise RuntimeError(f"download cache is not owned by current user: {path}")
    except (AttributeError, NotImplementedError):
        pass
    return path


BUILD_LOCK_PATH = Path("data/.fmrb3_build.lock")


def build(
    n_jobs: int = 4,
    skip_download: bool = False,
    download_cache: Path | None = None,
    force_rebuild: bool = False,
) -> dict:
    BUILD_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = os.open(BUILD_LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(
            f"FMRB-3 dataset build lock already exists: {BUILD_LOCK_PATH}; another build may be active, "
            "or a crashed build requires manual provenance review"
        ) from exc
    try:
        os.write(lock_fd, f"pid={os.getpid()}\n".encode())
        return _build_impl(n_jobs, skip_download, download_cache, force_rebuild)
    finally:
        os.close(lock_fd)
        try:
            BUILD_LOCK_PATH.unlink()
        except FileNotFoundError:
            pass


def _build_impl(
    n_jobs: int = 4,
    skip_download: bool = False,
    download_cache: Path | None = None,
    force_rebuild: bool = False,
) -> dict:
    canonical_exists = MANIFEST_PATH.exists() or (OUT_DIR.exists() and any(OUT_DIR.glob("*.csv")))
    if canonical_exists and not force_rebuild:
        raise FileExistsError(
            "canonical FMRB-3 dataset already exists; refusing to overwrite immutable evidence. "
            "Use --force-rebuild only after explicit provenance review."
        )

    tmp = download_cache or _secure_default_cache()
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(tmp, 0o700)
        if hasattr(os, "getuid") and tmp.stat().st_uid != os.getuid():
            raise RuntimeError(f"download cache is not owned by current user: {tmp}")
    except (AttributeError, NotImplementedError):
        pass
    download_seconds: dict[str, float] = {}
    if not skip_download:
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            futures = {pool.submit(download_candidate, sym, tmp): sym for sym in VALIDATION_CANDIDATES}
            for fut in as_completed(futures):
                sym, _path, sec = fut.result()
                download_seconds[sym] = sec
                print(f"downloaded {sym} in {sec:.1f}s", flush=True)

    audit_path = Path("data/fmrb3_design/candidate_universe_audit.csv")
    with audit_path.open(newline="") as f:
        audit_rows = list(csv.DictReader(f))
    scan_path = Path("data/fmrb3_design/binance_usdt_listing_scan_20261221.json")
    if sha256_file(scan_path) != LISTING_SCAN_SHA256:
        raise RuntimeError("frozen listing-scan hash mismatch")
    scan_rows = {
        row["symbol"]: row
        for row in json.loads(scan_path.read_text())
    }
    if sha256_file(audit_path) != CANDIDATE_AUDIT_SHA256:
        raise RuntimeError("frozen candidate-universe audit hash mismatch")
    frozen_included = sorted(row["symbol"] for row in audit_rows if row["include"] == "1")
    if frozen_included != sorted(VALIDATION_CANDIDATES):
        raise RuntimeError("frozen candidate audit inclusion set does not match the implementation validation cohort")

    entries: dict[str, dict] = {}
    quality: dict[str, dict] = {}
    included: list[str] = []
    excluded: dict[str, list[str]] = {}

    # Audit the complete frozen validation cohort before touching canonical
    # outputs. A single failed candidate must not leave a partially rebuilt
    # dataset beside the old immutable manifest.
    validation_sources: dict[str, Path] = {}
    for sym in VALIDATION_CANDIDATES:
        src = tmp / cache_name(sym)
        if not src.exists():
            raise FileNotFoundError(f"missing downloaded cache for {sym}: {src}")
        df = read_symbol_csv(src)
        first_actual = pd.Timestamp(scan_rows[sym]["first_utc"])
        ok, reasons, stats = audit_candidate_quality(df, first_actual)
        quality[sym] = {"included": ok, "reasons": reasons, **stats}
        if ok:
            validation_sources[sym] = src
            included.append(sym)
        else:
            excluded[sym] = reasons

    if excluded:
        raise RuntimeError(f"frozen validation cohort failed quality audit; no substitution is permitted: {excluded}")
    entry_map = json.loads(Path("data/fmrb3_design/validation_entry_months.json").read_text())
    derived_entries = {sym: quality[sym].get("entry_month") for sym in included}
    if entry_map != derived_entries:
        raise RuntimeError("frozen validation-entry map does not match the deterministic quality audit")

    for sym in DEVELOPMENT_ASSETS:
        src = SOURCE_CACHE / cache_name(sym)
        dst = OUT_DIR / cache_name(sym)
        rows, first, last = truncate_write(src, dst)
        entries[sym] = {"sha256": sha256_file(dst), "rows": rows, "first": first, "last": last, "role": "development"}

    for sym in VALIDATION_CANDIDATES:
        src = validation_sources[sym]
        dst = OUT_DIR / cache_name(sym)
        rows, first, last = truncate_write(src, dst)
        entries[sym] = {"sha256": sha256_file(dst), "rows": rows, "first": first, "last": last, "role": "validation"}

    manifest = {
        "protocol": PROTOCOL_VERSION,
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "grid_start": GRID_START,
        "grid_end_exclusive": GRID_END,
        "quality_window": [QUALITY_START, QUALITY_END],
        "validation_entry_months": {sym: quality[sym].get("entry_month") for sym in included},
        "candidate_audit_sha256": sha256_file(audit_path),
        "included_validation_assets": included,
        "excluded_validation_assets": excluded,
        "quality": quality,
        "files": entries,
        "download_seconds": download_seconds,
    }
    write_json_atomic(MANIFEST_PATH, manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--download-cache", type=Path, default=None)
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()
    manifest = build(args.jobs, args.skip_download, args.download_cache, args.force_rebuild)
    print(json.dumps({
        "included": len(manifest["included_validation_assets"]),
        "excluded": len(manifest["excluded_validation_assets"]),
        "manifest": str(MANIFEST_PATH),
    }, indent=2))


if __name__ == "__main__":
    main()
