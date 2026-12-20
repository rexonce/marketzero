"""Scan Binance bStock notices for record/activation timing seams.

A delayed global ERC-8056 multiplier can diverge from record-date entitlement
when conversion or withdrawal paths remain open after the record snapshot.
This scanner is measurement infrastructure only: it parses public notices and
flags windows for forward investigation; it does not imply an executable edge.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

UTC_DT = re.compile(r"(20\d{2}-\d{2}-\d{2} \d{2}:\d{2}) \(UTC\)")
SYMBOL_TOKEN = re.compile(r"\b([A-Z]{2,8})B\b")
UTC_DT_TEXT = r"20\d{2}-\d{2}-\d{2} \d{2}:\d{2} \(UTC\)"
NO_UTC_GAP = r"(?:(?!" + UTC_DT_TEXT + r").){0,180}"


def parse_utc(text: str) -> int | None:
    match = UTC_DT.search(text)
    if not match:
        return None
    return int(datetime.strptime(match.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp())


def iso(ts: int | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def extract_time(text: str, pattern: str) -> int | None:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    return parse_utc(match.group(0)) if match else None


def extract_symbols(row: dict) -> list[str]:
    text = f"{row.get('title', '')}\n{row.get('text', '')}"
    found = []
    for match in SYMBOL_TOKEN.finditer(text):
        base = match.group(1)
        if base not in found:
            found.append(base)
    return found


def parse_notice(row: dict) -> dict:
    text = row.get("text") or ""
    title = row.get("title") or ""
    combined = re.sub(r"\s+", " ", f"{title}\n{text}")
    snapshot_ts = extract_time(combined, r"snapshot at 20\d{2}-\d{2}-\d{2} \d{2}:\d{2} \(UTC\)")
    activation_ts = extract_time(combined, r"multiplier adjustment at 20\d{2}-\d{2}-\d{2} \d{2}:\d{2} \(UTC\)")
    withdrawal_ts = extract_time(
        combined,
        rf"(?:at\s+)?{UTC_DT_TEXT}{NO_UTC_GAP}deposits and withdrawals{NO_UTC_GAP}(?:suspended|suspend)"
        rf"|deposits and withdrawals{NO_UTC_GAP}(?:suspended|suspend){NO_UTC_GAP}(?:at\s+)?{UTC_DT_TEXT}",
    )
    conversion_not_affected = bool(re.search(r"token conversion service[^\n.]*will not be affected", combined, flags=re.IGNORECASE))
    conversion_suspension_ts = None
    if not conversion_not_affected:
        conversion_suspension_ts = extract_time(
            combined,
            rf"(?:at\s+)?{UTC_DT_TEXT}{NO_UTC_GAP}token conversion service{NO_UTC_GAP}(?:suspended|suspend)"
            rf"|token conversion service{NO_UTC_GAP}(?:suspended|suspend){NO_UTC_GAP}(?:at\s+)?{UTC_DT_TEXT}",
        )
        if conversion_suspension_ts is None:
            conversion_suspension_ts = extract_time(
                combined,
                rf"(?:at\s+)?{UTC_DT_TEXT}{NO_UTC_GAP}conversion service{NO_UTC_GAP}(?:suspended|suspend)"
                rf"|conversion service{NO_UTC_GAP}(?:suspended|suspend){NO_UTC_GAP}(?:at\s+)?{UTC_DT_TEXT}",
            )
    published_ts = None
    if row.get("published_at"):
        try:
            published_ts = int(datetime.fromisoformat(str(row["published_at"]).replace("Z", "+00:00")).timestamp())
        except (TypeError, ValueError):
            published_ts = None
    delay_hours = None if snapshot_ts is None or activation_ts is None else (activation_ts - snapshot_ts) / 3600
    published_after_snapshot_hours = None if snapshot_ts is None or published_ts is None else (published_ts - snapshot_ts) / 3600
    withdrawal_open_hours = None if snapshot_ts is None or withdrawal_ts is None else max(0, withdrawal_ts - snapshot_ts) / 3600
    conversion_open = conversion_not_affected or (conversion_suspension_ts is not None and snapshot_ts is not None and conversion_suspension_ts > snapshot_ts)
    withdrawal_open = withdrawal_open_hours is not None and withdrawal_open_hours > 2
    seam_flag = bool(delay_hours is not None and delay_hours > 2 and (withdrawal_open or conversion_open))
    if seam_flag and conversion_open and withdrawal_open:
        severity = "high"
    elif seam_flag:
        severity = "medium"
    elif delay_hours is not None and delay_hours > 2:
        severity = "watch"
    else:
        severity = "none"
    return {
        "event_type": "bstock_activation_seam_scan",
        "research_only": True,
        "notice_id": row.get("id"),
        "notice_code": row.get("code"),
        "title": title,
        "published_at": row.get("published_at"),
        "symbols": extract_symbols(row),
        "snapshot_utc": iso(snapshot_ts),
        "multiplier_activation_utc": iso(activation_ts),
        "withdrawal_suspension_utc": iso(withdrawal_ts),
        "conversion_suspension_utc": iso(conversion_suspension_ts),
        "conversion_not_affected": conversion_not_affected,
        "activation_minus_snapshot_hours": delay_hours,
        "published_minus_snapshot_hours": published_after_snapshot_hours,
        "announced_after_snapshot": published_after_snapshot_hours is not None and published_after_snapshot_hours > 0,
        "withdrawal_open_after_snapshot_hours": withdrawal_open_hours,
        "conversion_open_after_snapshot": conversion_open,
        "seam_flag": seam_flag,
        "severity": severity,
    }


def scan_rows(rows: list[dict]) -> list[dict]:
    return [parse_notice(row) for row in rows if "bstock" in ((row.get("text") or "") + (row.get("title") or "")).lower()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-severity", choices=["none", "watch", "medium", "high"], default="watch")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    order = {"none": 0, "watch": 1, "medium": 2, "high": 3}
    parsed = [row for row in scan_rows(rows) if order[row["severity"]] >= order[args.min_severity]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for row in parsed:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(parsed), "high": sum(row["severity"] == "high" for row in parsed), "out": str(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
