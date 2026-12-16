#!/usr/bin/env python3
"""Extract exact bStock record snapshot events from Binance announcement surveillance."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SNAPSHOT_RE = re.compile(
    r"Users with (?P<symbols>.*?)\s+holding(?:s)?(?:\s+[A-Z0-9]+)?\s+on the record date snapshot at\s+(?P<time>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*\(UTC\)",
    re.IGNORECASE,
)
SYMBOL_RE = re.compile(r"[A-Z0-9]+B")
SENTENCE_END_RE = re.compile(r"(?<!\d)[.!?](?!\d)")


def extract_snapshot_events(text: str, announcement: dict | None = None) -> list[dict]:
    normalized = " ".join(str(text).replace("\xa0", " ").split())
    events = []
    for start in [match.start() for match in re.finditer(r"Users with ", normalized, re.IGNORECASE)]:
        tail = normalized[start:]
        end = SENTENCE_END_RE.search(tail)
        segment = tail[:end.start()] if end else tail
        match = SNAPSHOT_RE.match(segment)
        if match is None:
            continue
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
                    "announcement_code": announcement.get("code"),
                    "announcement_id": announcement.get("id"),
                    "announcement_title": announcement.get("title"),
                    "announcement_published_at": announcement.get("published_at"),
                    "announcement_observed_ts": announcement.get("observed_ts"),
                    "announcement_content_sha256": announcement.get("content_sha256"),
                })
            events.append(row)
    return events


def read_announcements(path: Path) -> list[dict]:
    versions = []
    latest_hash = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        versions.append(row)
        key = (row.get("code"), row.get("id"))
        observed = str(row.get("observed_ts") or "")
        if key not in latest_hash or observed >= latest_hash[key][0]:
            latest_hash[key] = (observed, row.get("content_sha256"))
    rows = []
    for row in versions:
        key = (row.get("code"), row.get("id"))
        for event in extract_snapshot_events(row.get("text") or "", row):
            event["announcement_version_is_latest"] = row.get("content_sha256") == latest_hash[key][1]
            rows.append(event)
    dedup = {}
    for row in rows:
        dedup[(row["symbol"], row["snapshot_utc"], row.get("announcement_code"), row.get("announcement_content_sha256"))] = row
    return [dedup[key] for key in sorted(dedup, key=lambda item: (item[1], item[0], str(item[2]), str(item[3])))]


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
