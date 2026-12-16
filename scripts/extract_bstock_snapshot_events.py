#!/usr/bin/env python3
"""Extract exact bStock record snapshot events from Binance announcement surveillance."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SNAPSHOT_RE = re.compile(
    r"Users with (?P<symbols>[^.!?]*?)\s+holding(?:s)?(?:\s+[A-Z0-9]+)?\s+on the record date snapshot at\s+(?P<time>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*\(UTC\)",
    re.IGNORECASE,
)
SYMBOL_RE = re.compile(r"[A-Z0-9]+B")


def extract_snapshot_events(text: str, announcement: dict | None = None) -> list[dict]:
    normalized = " ".join(str(text).replace("\xa0", " ").split())
    events = []
    for match in SNAPSHOT_RE.finditer(normalized):
        symbols = SYMBOL_RE.findall(match.group("symbols"))
        snapshot = match.group("time").replace(" ", "T") + ":00Z"
        for symbol in symbols:
            row = {
                "event_type": "bstock_record_snapshot_event",
                "symbol": symbol,
                "snapshot_utc": snapshot,
                "research_only": True,
            }
            if announcement:
                row.update({
                    "announcement_id": announcement.get("id"),
                    "announcement_title": announcement.get("title"),
                    "announcement_published_at": announcement.get("published_at"),
                    "announcement_content_sha256": announcement.get("content_sha256"),
                })
            events.append(row)
    return events


def read_announcements(path: Path) -> list[dict]:
    latest = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row.get("code"), row.get("id"))
        observed = str(row.get("observed_ts") or "")
        if key not in latest or observed >= str(latest[key].get("observed_ts") or ""):
            latest[key] = row
    rows = []
    for row in latest.values():
        rows.extend(extract_snapshot_events(row.get("text") or "", row))
    dedup = {}
    for row in rows:
        dedup[(row["symbol"], row["snapshot_utc"])] = row
    return [dedup[key] for key in sorted(dedup, key=lambda item: (item[1], item[0]))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--announcements", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read_announcements(args.announcements)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"events": len(rows), "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
