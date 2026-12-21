"""Artifact writers and finalization helpers for the frozen output contract."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterator

from environment import HORIZON
from harness import EpisodeResult


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")


def append_jsonl(handle, obj) -> None:
    handle.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def episode_record(result: EpisodeResult) -> dict:
    return {
        "row_id": result.row_id,
        "block_id": result.block_id,
        "cell_id": result.cell_id,
        "arm": result.arm,
        "policy": result.policy,
        "hidden_cell_id": result.hidden_cell_id,
        "actions": [
            {
                "time": x.time,
                "policy_action": x.policy_action,
                "applied_action": x.applied_action,
                "quality": x.quality,
            }
            for x in result.actions
        ],
        "feedback_times": [
            {
                "action_time": x.action_time,
                "action": x.action,
                "arrival_time": x.arrival_time,
                "value": x.value,
            }
            for x in result.feedback
        ],
        "audit_requests": [
            {"request_time": x.request_time, "arrival_time": x.arrival_time}
            for x in result.audits
        ],
        "audit_arrivals": [
            {"request_time": x.request_time, "arrival_time": x.arrival_time, "z": x.z}
            for x in result.audits
            if x.arrival_time < HORIZON
        ],
        "audit_message_provenance": [
            {
                "request_time": x.request_time,
                "eta_provenance": {"stream_id": x.eta_stream_id, "draw_index": x.eta_draw_index},
                "r_provenance": {"stream_id": x.r_stream_id, "draw_index": x.r_draw_index},
            }
            for x in result.audits
        ],
        "utility": result.utility,
        "noise_provenance": result.noise_provenance,
    }


def history_records(result: EpisodeResult) -> Iterator[dict]:
    for packet, action in zip(result.visible_history, result.actions):
        yield {
            "row_id": result.row_id,
            "block_id": result.block_id,
            "cell_id": result.cell_id,
            "arm": result.arm,
            "policy": result.policy,
            "time": action.time,
            "legal_visible_input": packet,
            "action": action.applied_action,
            "arrived_messages": {
                "feedback": packet.get("feedback", []),
                "audits": packet.get("audits", []),
            },
            "budget_state": {"remaining_budget": packet.get("remaining_budget")},
        }


INVARIANCE_FIELDNAMES = [
    "row_id", "pair_id", "first_information_time", "mismatch_time",
    "pre_information_equal", "post_information_divergence", "policy", "visible_inputs_equal",
]


def write_csv_rows(path: str | Path, fieldnames, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_hash_manifest(directory: str | Path, output_path: str | Path) -> dict:
    directory = Path(directory)
    output_path = Path(output_path)
    entries = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if path.resolve() == output_path.resolve():
            continue
        rel = path.relative_to(directory).as_posix()
        entries.append(
            {
                "file_path": rel,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    manifest = {"format": "dev-st-id-v2.sha256-manifest/1", "files": entries}
    write_json(output_path, manifest)
    return manifest


def finalize_run(run_dir: str | Path, status_payload: dict) -> dict:
    """Shared finalization path for successful, failed and STOP outcomes."""
    run_dir = Path(run_dir)
    write_json(run_dir / "logs" / "run_status.json", status_payload)
    return write_hash_manifest(run_dir, run_dir / "manifest" / "sha256_manifest.json")
