"""Append-only forward recorder for OKX equity corporate-action state transitions."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.okx_data import fetch_all_corporate_actions


def append_snapshot(path: Path, events: list[dict], error: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": datetime.now(timezone.utc).isoformat(), "events": events}
    if error is not None:
        row["error"] = error
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/okx_corporate_actions_forward.jsonl")
    ap.add_argument("--interval-secs", type=float, default=900.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    while True:
        try:
            events = fetch_all_corporate_actions()
            append_snapshot(out, events)
            print(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "events": len(events)}), flush=True)
        except Exception as exc:  # noqa: BLE001 - keep the forward tape alive through transient API failures
            append_snapshot(out, [], error=str(exc))
            print(json.dumps({"error": str(exc)}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
