"""Evaluate matured exact-triggered snapshot-race paper entries once each."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate_bstock_snapshot_race_forward import EXIT_OFFSETS_SECS
from scripts.freeze_bstock_snapshot_race_entry import parse_ms


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def entry_key(row: dict) -> str | None:
    return row.get("entry_freeze_sha256") or row.get("freeze_sha256")


def evaluation_complete(row: dict) -> bool:
    if row.get("status") != "evaluated":
        return False
    arms = row.get("arms") or []
    return bool(arms) and not any(arm.get("status") == "not_yet_reached" for arm in arms)


def pending_entries(entries: list[dict], evaluations: list[dict], now_ms: int, settle_buffer_secs: float = 10.0) -> list[dict]:
    completed = {
        str(row.get("entry_freeze_sha256"))
        for row in evaluations
        if row.get("entry_freeze_sha256") and evaluation_complete(row)
    }
    pending = []
    seen = set()
    for row in entries:
        if row.get("freeze_type") != "bstock_snapshot_race_entry_v1" or row.get("status") != "frozen_entry":
            continue
        key = entry_key(row)
        if not key or key in seen or key in completed:
            continue
        try:
            snapshot_ms = parse_ms(str(row["snapshot_utc"]))
        except (KeyError, TypeError, ValueError):
            continue
        maturity_ms = snapshot_ms + max(EXIT_OFFSETS_SECS) * 1000 + int(float(settle_buffer_secs) * 1000.0)
        if now_ms < maturity_ms:
            continue
        seen.add(key)
        pending.append(row)
    return pending


def evaluate_entry(repo_root: Path, entry: dict, entries_path: Path, spot_dir: Path, futures_dir: Path, out: Path) -> dict:
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "evaluate_bstock_snapshot_race_forward.py"),
        "--entry-freeze", str(entries_path.resolve()),
        "--spot-race-dir", str(spot_dir.resolve()),
        "--futures-depth-dir", str(futures_dir.resolve()),
        "--out", str(out.resolve()),
        "--symbol", str(entry.get("symbol") or ""),
        "--freeze-sha256", str(entry_key(entry)),
    ]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=120)
    return {
        "symbol": entry.get("symbol"),
        "entry_freeze_sha256": entry_key(entry),
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-500:],
    }


def normalize_cli_paths(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("entries", "evaluations", "spot_race_dir", "futures_depth_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--spot-race-dir", type=Path, required=True)
    parser.add_argument("--futures-depth-dir", type=Path, required=True)
    parser.add_argument("--interval-secs", type=float, default=30.0)
    parser.add_argument("--settle-buffer-secs", type=float, default=10.0)
    parser.add_argument("--once", action="store_true")
    args = normalize_cli_paths(parser.parse_args())
    repo_root = Path(__file__).resolve().parent.parent
    while True:
        now_ms = int(time.time() * 1000.0)
        entries = read_jsonl(args.entries)
        evaluations = read_jsonl(args.evaluations)
        pending = pending_entries(entries, evaluations, now_ms, args.settle_buffer_secs)
        results = [evaluate_entry(repo_root, row, args.entries, args.spot_race_dir, args.futures_depth_dir, args.evaluations) for row in pending]
        if results:
            print(json.dumps({"evaluated": results}), flush=True)
        if args.once:
            return 0
        time.sleep(max(1.0, float(args.interval_secs)))


if __name__ == "__main__":
    sys.exit(main())
