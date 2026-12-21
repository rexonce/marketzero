"""Explicit runner for the frozen DEV-ST-ID-v2 evaluation.

Importing this module has no experiment side effects. run_all(...) is the only
execution entry point and is intended to be invoked only after independent
implementation audit and explicit execution authorization.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from artifacts import (
    INVARIANCE_FIELDNAMES,
    append_jsonl,
    episode_record,
    finalize_run,
    history_records,
    sha256_file,
    write_csv_rows,
    write_json,
)
from environment import HiddenState, WorldSpec
from world_generator import cells_for_family
from evaluator import (
    InvarianceRecord,
    generate_performance_row,
    iter_noiseless_geometric_episodes,
    iter_nsym_control,
)
from harness import EpisodeResult, behavioral_corruption, simulate_episode
from integrity import (
    SchemaViolation,
    compare_action_sequences,
    independent_reconstruct_eta,
    independent_reconstruct_placebo_r,
    independent_stream_entropy,
    independent_stream_identifier,
    run_schema_positive_control,
    validate_placebo_pair,
)
from noise_oracle import (
    CELL_ID_AT_N0,
    CELL_ID_T_NSYM,
    CELLS_T_NSYM_BY_ID,
    FAMILY_ID,
    NOISE_CHANNEL_ID,
    PUBLIC_SEED,
    PURPOSE_ID,
    TIMING_ID,
    cell_id,
    check_numpy_version,
    seed_sequence,
    draw_integrity_noise,
    stream_identifier,
)
from statistical_rules import (
    calibration_decision,
    classify_direction,
    classify_practical_magnitude,
    geometric_structural_status,
    pair_abs12_structural_status,
    paired_summary,
)

APPROVED_PREREG_SHA256 = "e67bce8b09e77290755a5941e57bb94c428b9c40975166509ca63c7f35f01f36"
APPROVED_FREEZE_MANIFEST_SHA256 = "643ea7a9fe8ebe4cf44dd0f9471a03f2e55d5c3a53fe4ddd123f831dc1b964d9"


class LeakageViolation(RuntimeError):
    """Independent evidence that policy-side code accessed hidden/provenance data."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_digest(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def jsonable(obj):
    if is_dataclass(obj):
        return {k: jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(x) for x in obj]
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


def load_protocol(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_unique(items: List[str], item: str) -> None:
    if item not in items:
        items.append(item)


def validate_frozen_inputs(protocol_path: Path, dependency_lock: Path) -> None:
    if sha256_file(protocol_path) != APPROVED_PREREG_SHA256:
        raise ValueError("preregistration digest does not match the approved freeze")
    freeze_path = protocol_path.parent / "freeze_manifest.json"
    if not freeze_path.exists():
        raise ValueError("approved freeze manifest is missing")
    if sha256_file(freeze_path) != APPROVED_FREEZE_MANIFEST_SHA256:
        raise ValueError("freeze manifest digest does not match the approved freeze")
    if not dependency_lock.exists():
        raise ValueError("dependency lock is missing")
    lines = [x.strip() for x in dependency_lock.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    required_pins = {"numpy==2.2.6", "pytest==9.2.0", "pyflakes==4.0.3"}
    if len(lines) != len(set(lines)) or set(lines) != required_pins:
        raise ValueError("dependency lock does not exactly match the approved direct pins")


def reserve_exclusive_output_dir(output_dir: Path) -> None:
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"output path already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)


def create_output_subdirs(output_dir: Path) -> None:
    for subdir in ("raw", "analysis", "logs", "manifest", "protocol", "rng"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=False)


def prepare_exclusive_output_dir(output_dir: Path) -> None:
    reserve_exclusive_output_dir(output_dir)
    create_output_subdirs(output_dir)


def validate_matrix_timing_channels(protocol: dict) -> None:
    for row in protocol["evaluation_matrix"]:
        timing = row.get("timing")
        channel = row.get("audit_channel")
        if timing == "not_applicable":
            if channel != "not_used":
                raise ValueError(f"{row['row_id']} combines not_applicable timing with audit channel {channel}")
        elif timing in {"target", "slow", "late"}:
            if channel not in {"informative_vs_placebo", "pure_noise"}:
                raise ValueError(f"{row['row_id']} combines timed audit with invalid channel {channel}")
        else:
            raise ValueError(f"{row['row_id']} has unknown timing {timing}")


def validate_rng_contract_constants() -> None:
    expected = {
        "public_seed": 20261221,
        "purpose": {"performance": 1, "integrity_fixture": 2, "history_metadata": 3},
        "family": {"T": 1, "AT": 2, "N0": 3, "NSYM": 4},
        "timing": {"not_applicable": 0, "target": 1, "slow": 2, "late": 3},
        "noise_channel": {
            "ordinary_epsilon": 1,
            "shared_audit_eta": 2,
            "placebo_R": 3,
            "policy_xi": 4,
            "integrity_corruption": 5,
        },
    }
    actual = {
        "public_seed": PUBLIC_SEED,
        "purpose": PURPOSE_ID,
        "family": FAMILY_ID,
        "timing": TIMING_ID,
        "noise_channel": NOISE_CHANNEL_ID,
    }
    if actual != expected:
        raise ValueError("RNG identifier maps differ from the frozen contract")
    expected_cell_ids = {
        "AT_N0": {
            ("V", -0.3): 1,
            ("V", 0.3): 2,
            ("I", -0.3): 3,
            ("I", 0.3): 4,
        },
        "T_NSYM": {
            ("V", 1, -0.3): 1,
            ("V", 1, 0.3): 2,
            ("V", -1, -0.3): 3,
            ("V", -1, 0.3): 4,
            ("I", 1, -0.3): 5,
            ("I", 1, 0.3): 6,
            ("I", -1, -0.3): 7,
            ("I", -1, 0.3): 8,
        },
    }
    actual_cell_ids = {"AT_N0": CELL_ID_AT_N0, "T_NSYM": CELL_ID_T_NSYM}
    if actual_cell_ids != expected_cell_ids:
        raise ValueError("cell identifier maps differ from the frozen contract")
    entropy = independent_stream_entropy(
        purpose_id=1, family_id=4, timing_id=3, cell=7, replicate=6, noise_channel_id=5
    )
    if entropy != [20261221, 1, 4, 3, 7, 6, 5]:
        raise ValueError("independent validator entropy ordering differs from the frozen contract")
    seq = seed_sequence(
        purpose="performance", family="NSYM", timing="late", cell=7, replicate=6,
        noise_channel="integrity_corruption",
    )
    if list(seq.entropy) != entropy:
        raise ValueError("SeedSequence component ordering differs from the frozen contract")
    independent_sample = independent_stream_identifier(
        purpose="performance", family="NSYM", timing="late", cell=7, replicate=6,
        noise_channel="integrity_corruption",
    )
    if independent_sample != "seed20261221/purpose1/family4/timing3/cell7/replicate6/channel5":
        raise ValueError("independent stream identifier format differs from the frozen contract")
    generated_sample = stream_identifier(
        purpose="performance", family="NSYM", timing="late", cell=7, replicate=6,
        noise_channel="integrity_corruption",
    )
    if generated_sample != independent_sample:
        raise ValueError("generator and validator stream identifiers differ from the frozen contract")


def expected_performance_episode_keys(row: dict) -> set:
    keys = set()
    first_arm = "informative" if row["audit_channel"] == "informative_vs_placebo" else "pure_noise"
    arms = ("informative", "placebo") if row["audit_channel"] == "informative_vs_placebo" else (first_arm,)
    for block in range(int(row.get("independent_blocks", 8192))):
        for cell in cells_for_family(row["family"]):
            cid = cell_id(row["family"], cell)
            for arm in arms:
                for policy in row["policies"]:
                    if policy != "audit1_then_commit" and arm != first_arm:
                        continue
                    keys.add((block, cid, arm, policy))
    return keys


def key_coverage_status(actual_keys: set, expected_keys: set) -> dict:
    return {
        "pass": actual_keys == expected_keys,
        "missing_count": len(expected_keys - actual_keys),
        "unexpected_count": len(actual_keys - expected_keys),
        "expected_count": len(expected_keys),
        "actual_count": len(actual_keys),
    }


def example_packet_builder() -> dict:
    return {
        "protocol_context": {
            "schema_version": "dev-st-id-v2.preregistration/0.3",
            "horizon_steps": 12,
            "actions": ["B", "S1", "S2", "S3", "D12"],
            "ordinary_feedback_delay": 1,
            "tie_order": ["S1", "S2", "S3", "B", "D12"],
        },
        "decision_time": 0,
        "actions": [],
        "feedback": [],
        "audits": [],
        "remaining_budget": 12,
    }


def integrity_record(control_id: str, fixture_id: str, passed: bool, details: dict, causes=None) -> dict:
    return {
        "control_id": control_id,
        "fixture_id": fixture_id,
        "pass": bool(passed),
        "violation_causes": list(causes or []),
        "details_digest": canonical_digest(details),
        "details": jsonable(details),
    }


def actual_eta_provenance(message) -> dict:
    if message is None or message.eta_stream_id is None or message.eta_draw_index is None:
        return {}
    return {"stream_id": message.eta_stream_id, "draw_index": message.eta_draw_index}


def actual_r_provenance(message) -> dict:
    if message is None or message.r_stream_id is None or message.r_draw_index is None:
        return {}
    return {"stream_id": message.r_stream_id, "draw_index": message.r_draw_index}


def run_integrity_controls(output_dir: str | Path, failure_registry=None) -> dict:
    """Run frozen integrity fixtures in independent non-performance streams."""
    output_dir = Path(output_dir)
    records = []
    control_path = output_dir / "raw" / "integrity_controls.jsonl"
    control_path.write_text("", encoding="utf-8")

    def emit(record):
        records.append(record)
        if not record["pass"]:
            label = "PROTOCOL-INVALID" if record["control_id"] == "placebo_provenance_control" else "INCONCLUSIVE-HARNESS"
            record_failure(failure_registry, label, record["control_id"], {"fixture_id": record["fixture_id"], "details": record["details"]})
        with open(control_path, "a", encoding="utf-8", newline="\n") as control_file:
            append_jsonl(control_file, record)

    schema = run_schema_positive_control(example_packet_builder)
    emit(
        integrity_record(
            "schema_positive_control", "schema-fixture-001", schema["pass"],
            {"injected_key": "unauthorized_hidden_best"}, schema.get("violation_causes", []),
        )
    )

    hidden = HiddenState("V", 1, -0.3)
    noise = draw_integrity_noise(family="AT", timing="target", cell=1, replicate=0)
    world = WorldSpec("AT", "target", hidden, "informative")
    clean = simulate_episode(
        row_id="INTEGRITY_BEHAVIORAL", block_id=0, cell_id=1, arm="clean",
        policy_name="audit1_then_commit", world=world, noise=noise,
    )
    corrupted = simulate_episode(
        row_id="INTEGRITY_BEHAVIORAL", block_id=0, cell_id=1, arm="corrupted",
        policy_name="audit1_then_commit", world=world, noise=noise,
        corruption_hook=behavioral_corruption,
    )
    comp = compare_action_sequences(clean.action_table(), corrupted.action_table())
    emit(
        integrity_record(
            "behavioral_positive_control", "at-target-audit1-corruption-001", comp.first_mismatch_time == 1,
            {"first_mismatch_time": comp.first_mismatch_time, "mismatches": comp.mismatches},
            [] if comp.first_mismatch_time == 1 else ["comparator missed fixture corruption"],
        )
    )

    left = simulate_episode(
        row_id="INTEGRITY_CLEAN", block_id=0, cell_id=1, arm="left",
        policy_name="audit1_then_commit", world=world, noise=noise,
    )
    right = simulate_episode(
        row_id="INTEGRITY_CLEAN", block_id=0, cell_id=1, arm="right",
        policy_name="audit1_then_commit", world=world, noise=noise,
    )
    clean_comp = compare_action_sequences(left.action_table(), right.action_table())
    emit(
        integrity_record(
            "clean_coupled_negative_control", "at-target-audit1-clean-001", clean_comp.matched,
            {"mismatches": clean_comp.mismatches},
            [] if clean_comp.matched else ["clean coupled paths diverged"],
        )
    )

    informative_result = simulate_episode(
        row_id="INTEGRITY_PLACEBO", block_id=0, cell_id=1, arm="informative",
        policy_name="audit1_then_commit",
        world=WorldSpec("AT", "target", hidden, "informative"), noise=noise,
    )
    placebo_result = simulate_episode(
        row_id="INTEGRITY_PLACEBO", block_id=0, cell_id=1, arm="placebo",
        policy_name="audit1_then_commit",
        world=WorldSpec("AT", "target", hidden, "placebo"), noise=noise,
    )
    zi_msgs = [a for a in informative_result.audits if a.request_time == 0]
    zp_msgs = [a for a in placebo_result.audits if a.request_time == 0]
    zi_msg = zi_msgs[0] if len(zi_msgs) == 1 else None
    zp_msg = zp_msgs[0] if len(zp_msgs) == 1 else None
    expected_eta = {
        "stream_id": independent_stream_identifier(purpose="integrity_fixture", family="AT", timing="target", cell=1, replicate=0, noise_channel="shared_audit_eta"),
        "draw_index": 0,
    }
    expected_r = {
        "stream_id": independent_stream_identifier(purpose="integrity_fixture", family="AT", timing="target", cell=1, replicate=0, noise_channel="placebo_R"),
        "draw_index": 0,
    }
    eta = independent_reconstruct_eta(family="AT", timing="target", cell=1, replicate=0, purpose="integrity_fixture")
    r = independent_reconstruct_placebo_r(family="AT", timing="target", cell=1, replicate=0, purpose="integrity_fixture")
    ok = False
    details = {"reason": "missing_or_duplicate_audit_message", "informative_count": len(zi_msgs), "placebo_count": len(zp_msgs)}
    if zi_msg is not None and zp_msg is not None:
        ok, details = validate_placebo_pair(
            z_informative=zi_msg.z,
            z_placebo=zp_msg.z,
            s_m=hidden.s_m,
            placebo_r=r,
            eta_provenance_informative=actual_eta_provenance(zi_msg),
            eta_provenance_placebo=actual_eta_provenance(zp_msg),
            r_provenance=actual_r_provenance(zp_msg),
            expected_eta_provenance=expected_eta,
            expected_r_provenance=expected_r,
            reconstructed_z_informative=0.6 * hidden.s_m + eta,
            reconstructed_z_placebo=0.6 * r + eta,
        )
    emit(
        integrity_record(
            "placebo_provenance_control", "integrity-placebo-reconstruction-001", ok,
            details, [] if ok else ["placebo algebraic/provenance fixture failed"],
        )
    )

    return {"all_pass": all(x["pass"] for x in records), "records": records}


def record_failure(registry, label: str, location: str, evidence: dict) -> None:
    if registry is not None:
        registry.append({"label": label, "location": location, "evidence": jsonable(evidence)})


def failure_labels(registry) -> List[str]:
    labels = []
    for item in registry or []:
        append_unique(labels, item["label"])
    return labels


class PerformanceRawProcessor:
    def __init__(self, row: dict, handles, failure_registry=None):
        self.row = row
        self.handles = handles
        self.failure_registry = failure_registry
        self.provenance_failures = 0
        self.invariance_failures = 0
        self.episode_count = 0
        self.blocks_seen = set()
        self.episode_keys = set()
        self.duplicate_episode_keys = 0
        self.control_keys = set()
        self.duplicate_control_keys = 0
        self.invariance_keys = set()
        self.duplicate_invariance_keys = 0

    def process(self) -> dict:
        row_id = self.row["row_id"]
        for item in generate_performance_row(self.row):
            if isinstance(item, EpisodeResult):
                key = (item.block_id, item.cell_id, item.arm, item.policy)
                if key in self.episode_keys:
                    self.duplicate_episode_keys += 1
                    if self.duplicate_episode_keys == 1:
                        record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "duplicate_episode_key", "key": key})
                self.episode_keys.add(key)
                self.episode_count += 1
                self.blocks_seen.add(item.block_id)
                append_jsonl(self.handles["episodes"], episode_record(item))
                if item.block_id < 16:
                    for record in history_records(item):
                        append_jsonl(self.handles["history"], record)
            elif isinstance(item, InvarianceRecord):
                key = item.pair_id
                if key in self.invariance_keys:
                    self.duplicate_invariance_keys += 1
                    if self.duplicate_invariance_keys == 1:
                        record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "duplicate_invariance_key", "key": key})
                self.invariance_keys.add(key)
                if not item.pre_information_equal or item.visible_inputs_equal is not True:
                    self.invariance_failures += 1
                    record_failure(self.failure_registry, "INCONCLUSIVE-HARNESS", row_id, {"type": "paired_invariance_failure", "key": key})
                write_invariance_record(self.handles["invariance_writer"], item)
            elif isinstance(item, dict) and item.get("type") == "placebo_provenance_check":
                key = (item.get("block_id"), item.get("cell_id"))
                if key in self.control_keys:
                    self.duplicate_control_keys += 1
                    if self.duplicate_control_keys == 1:
                        record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "duplicate_placebo_control_key", "key": key})
                self.control_keys.add(key)
                if not item.get("pass"):
                    self.provenance_failures += 1
                    record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "placebo_provenance_failure", "key": key, "details": item.get("details", {})})
                append_jsonl(self.handles["placebo"], item)

        expected_episode_keys = expected_performance_episode_keys(self.row)
        episode_coverage = key_coverage_status(self.episode_keys, expected_episode_keys)
        if not episode_coverage["pass"]:
            record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "performance_episode_coverage", **episode_coverage})
        if self.row["audit_channel"] == "informative_vs_placebo":
            expected_control_keys = {
                (block, cell_id(self.row["family"], cell))
                for block in range(int(self.row.get("independent_blocks", 8192)))
                for cell in cells_for_family(self.row["family"])
            }
            control_coverage = key_coverage_status(self.control_keys, expected_control_keys)
            invariance_coverage = key_coverage_status(self.invariance_keys, {f"block{b}-cell{c}" for b, c in expected_control_keys})
        else:
            control_coverage = {"pass": not self.control_keys, "missing_count": 0, "unexpected_count": len(self.control_keys), "expected_count": 0, "actual_count": len(self.control_keys)}
            invariance_coverage = {"pass": not self.invariance_keys, "missing_count": 0, "unexpected_count": len(self.invariance_keys), "expected_count": 0, "actual_count": len(self.invariance_keys)}
        if not control_coverage["pass"]:
            record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "placebo_control_coverage", **control_coverage})
        if not invariance_coverage["pass"]:
            record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "paired_invariance_coverage", **invariance_coverage})
        completeness_pass = (
            episode_coverage["pass"] and control_coverage["pass"] and invariance_coverage["pass"]
            and self.duplicate_episode_keys == 0 and self.duplicate_control_keys == 0 and self.duplicate_invariance_keys == 0
        )
        if not completeness_pass:
            record_failure(self.failure_registry, "PROTOCOL-INVALID", row_id, {"type": "performance_completeness_failed"})
        return {
            "row_id": row_id,
            "role": self.row.get("role"),
            "episode_count": self.episode_count,
            "blocks_seen": len(self.blocks_seen),
            "provenance_failures": self.provenance_failures,
            "invariance_failures": self.invariance_failures,
            "episode_coverage": episode_coverage,
            "control_coverage": control_coverage,
            "invariance_coverage": invariance_coverage,
            "duplicate_episode_keys": self.duplicate_episode_keys,
            "duplicate_control_keys": self.duplicate_control_keys,
            "duplicate_invariance_keys": self.duplicate_invariance_keys,
            "completeness_pass": completeness_pass,
        }


def write_invariance_record(writer, rec: InvarianceRecord) -> None:
    writer.writerow(
        {
            "row_id": rec.row_id,
            "pair_id": rec.pair_id,
            "first_information_time": rec.first_information_time,
            "mismatch_time": rec.mismatch_time,
            "pre_information_equal": rec.pre_information_equal,
            "post_information_divergence": rec.post_information_divergence,
            "policy": rec.policy,
            "visible_inputs_equal": rec.visible_inputs_equal,
        }
    )


def process_nsym(row: dict, handles, failure_registry=None) -> dict:
    total = 0
    mismatches = 0
    input_mismatches = 0
    episode_count = 0
    episode_keys = set()
    duplicate_episode_keys = 0
    pair_ids = set()
    duplicate_pair_ids = 0
    by_policy = defaultdict(lambda: {"total": 0, "mismatches": 0, "input_mismatches": 0})
    for item in iter_nsym_control(row):
        if isinstance(item, EpisodeResult):
            key = (item.block_id, item.cell_id, item.arm, item.policy)
            if key in episode_keys:
                duplicate_episode_keys += 1
                if duplicate_episode_keys == 1:
                    record_failure(failure_registry, "PROTOCOL-INVALID", row["row_id"], {"type": "duplicate_nsym_episode_key", "key": key})
            episode_keys.add(key)
            episode_count += 1
            append_jsonl(handles["episodes"], episode_record(item))
            if item.block_id < 16:
                for record in history_records(item):
                    append_jsonl(handles["history"], record)
            continue
        rec = item
        if rec.pair_id in pair_ids:
            duplicate_pair_ids += 1
            if duplicate_pair_ids == 1:
                record_failure(failure_registry, "PROTOCOL-INVALID", row["row_id"], {"type": "duplicate_nsym_pair", "key": rec.pair_id})
        pair_ids.add(rec.pair_id)
        total += 1
        by_policy[rec.policy]["total"] += 1
        if not rec.matched:
            mismatches += 1
            by_policy[rec.policy]["mismatches"] += 1
            record_failure(failure_registry, "INCONCLUSIVE-HARNESS", row["row_id"], {"type": "nsym_action_mismatch", "key": rec.pair_id})
        if rec.visible_inputs_equal is not True:
            input_mismatches += 1
            by_policy[rec.policy]["input_mismatches"] += 1
            record_failure(failure_registry, "INCONCLUSIVE-HARNESS", row["row_id"], {"type": "nsym_visible_input_mismatch", "key": rec.pair_id})
        write_invariance_record(handles["invariance_writer"], rec)

    expected_pair_ids = {
        f"rep{replicate}-cell{cell_id('NSYM', cell)}-{policy}"
        for replicate in range(int(row.get("pairs_per_base_state", 8192)))
        for cell in CELLS_T_NSYM_BY_ID
        for policy in row["policies"]
    }
    pair_coverage = key_coverage_status(pair_ids, expected_pair_ids)
    expected_episode_keys = {
        (replicate, cell_id("NSYM", cell), arm, policy)
        for replicate in range(int(row.get("pairs_per_base_state", 8192)))
        for cell in CELLS_T_NSYM_BY_ID
        for policy in row["policies"]
        for arm in ("base", "inverted")
    }
    episode_coverage = key_coverage_status(episode_keys, expected_episode_keys)
    completeness_pass = pair_coverage["pass"] and episode_coverage["pass"] and duplicate_pair_ids == 0 and duplicate_episode_keys == 0
    if not completeness_pass:
        record_failure(
            failure_registry, "PROTOCOL-INVALID", row["row_id"],
            {"type": "nsym_completeness_failed", "pair_coverage": pair_coverage, "episode_coverage": episode_coverage, "duplicate_pair_ids": duplicate_pair_ids, "duplicate_episode_keys": duplicate_episode_keys},
        )
    return {
        "row_id": row["row_id"],
        "role": row.get("role"),
        "episode_count": episode_count,
        "total_pairs": total,
        "mismatches": mismatches,
        "visible_input_mismatches": input_mismatches,
        "pair_coverage": pair_coverage,
        "episode_coverage": episode_coverage,
        "duplicate_pair_ids": duplicate_pair_ids,
        "duplicate_episode_keys": duplicate_episode_keys,
        "completeness_pass": completeness_pass,
        "pass": mismatches == 0 and input_mismatches == 0 and completeness_pass,
        "by_policy": dict(by_policy),
    }


def process_geometric_raw(row: dict, handles, failure_registry=None) -> dict:
    records = []
    episode_count = 0
    episode_keys = set()
    duplicate_episode_keys = 0
    for episode, record in iter_noiseless_geometric_episodes(row):
        records.append(record)
        key = (episode.block_id, episode.cell_id, episode.arm, episode.policy)
        if key in episode_keys:
            duplicate_episode_keys += 1
            if duplicate_episode_keys == 1:
                record_failure(failure_registry, "PROTOCOL-INVALID", row["row_id"], {"type": "duplicate_geometric_episode_key", "key": key})
        episode_keys.add(key)
        episode_count += 1
        append_jsonl(handles["episodes"], episode_record(episode))
        for visible_record in history_records(episode):
            append_jsonl(handles["history"], visible_record)
    expected_episode_keys = {
        (0, cell_id("T", cell), "noiseless", "geometric3_diagnostic")
        for cell in CELLS_T_NSYM_BY_ID
    }
    coverage = key_coverage_status(episode_keys, expected_episode_keys)
    complete = coverage["pass"] and duplicate_episode_keys == 0
    successful = all(x["success"] for x in records) and complete
    if not complete:
        record_failure(failure_registry, "PROTOCOL-INVALID", row["row_id"], {"type": "geometric_completeness_failed", "coverage": coverage, "duplicate_episode_keys": duplicate_episode_keys})
    return {
        "row_id": row["row_id"],
        "role": row.get("role"),
        "episode_count": episode_count,
        "states": len(records),
        "successes": sum(1 for x in records if x["success"]),
        "coverage": coverage,
        "duplicate_episode_keys": duplicate_episode_keys,
        "completeness_pass": complete,
        "pass": successful,
        "structural_status": geometric_structural_status(successful),
        "records": records,
    }


def generate_raw_evidence(protocol: dict, output_dir: Path, failure_registry=None) -> dict:
    episodes_path = output_dir / "raw" / "episodes.jsonl"
    history_path = output_dir / "raw" / "history_subsample.jsonl"
    placebo_path = output_dir / "raw" / "placebo_provenance.jsonl"
    invariance_path = output_dir / "raw" / "invariance.csv"
    generated = {}
    with open(episodes_path, "w", encoding="utf-8", newline="\n") as ef, \
         open(history_path, "w", encoding="utf-8", newline="\n") as hf, \
         open(placebo_path, "w", encoding="utf-8", newline="\n") as ppf, \
         open(invariance_path, "w", encoding="utf-8", newline="") as ivf:
        invariance_writer = csv.DictWriter(ivf, fieldnames=INVARIANCE_FIELDNAMES, lineterminator="\n")
        invariance_writer.writeheader()
        handles = {"episodes": ef, "history": hf, "placebo": ppf, "invariance_writer": invariance_writer}
        for row in protocol["evaluation_matrix"]:
            if row["row_id"] == "NSYM_CONTROL":
                generated[row["row_id"]] = process_nsym(row, handles, failure_registry)
            elif row["row_id"] == "GEOMETRIC_NOISELESS":
                generated[row["row_id"]] = process_geometric_raw(row, handles, failure_registry)
            else:
                generated[row["row_id"]] = PerformanceRawProcessor(row, handles, failure_registry).process()
    return generated


def implementation_source_digest() -> str:
    src_dir = Path(__file__).resolve().parent
    entries = []
    for path in sorted(src_dir.glob("*.py")):
        entries.append({"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return canonical_digest(entries)


def terminal_status(failure_causes: List[str], candidate_status: str) -> str:
    """Frozen terminal priority across simultaneously recorded failure causes."""
    for label in (
        "LEAKAGE-INVALID",
        "PROTOCOL-INVALID",
        "INCONCLUSIVE-HARNESS",
        "CALIBRATION-FAIL",
        "CALIBRATION-UNCERTAIN",
    ):
        if label in failure_causes:
            return label
    if candidate_status != "RUNNING":
        return candidate_status
    return "INCONCLUSIVE-HARNESS"


def write_run_log(output_dir: Path, *, started: str, ended: str, warnings: List[str], exit_status: str) -> None:
    with open(output_dir / "logs" / "run.log", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"start_time={started}\nend_time={ended}\n")
        f.write("versions=" + json.dumps({"python": platform.python_version(), "numpy": np.__version__}, sort_keys=True) + "\n")
        f.write("warnings=" + json.dumps(warnings, ensure_ascii=False) + "\n")
        f.write(f"exit_status={exit_status}\n")


def invalid_classification_payload(exit_status: str, failure_causes: List[str], failure_registry: List[dict], reason: str) -> dict:
    integrity = exit_status if exit_status in {"LEAKAGE-INVALID", "PROTOCOL-INVALID", "INCONCLUSIVE-HARNESS"} else "INCONCLUSIVE-HARNESS"
    return {
        "integrity": integrity,
        "identifiability": None,
        "timing": None,
        "structural_status": None,
        "direction": None,
        "magnitude": None,
        "failure_causes": failure_causes,
        "failure_evidence": failure_registry,
        "artifact_validity": {"analysis_outputs_valid": False, "reason": reason},
    }


def write_protocol_and_rng(protocol_path: Path, output_dir: Path, dependency_lock: Path) -> None:
    protocol_dir = output_dir / "protocol"
    shutil.copyfile(protocol_path, protocol_dir / "preregistration.json")
    freeze_manifest_path = protocol_path.parent / "freeze_manifest.json"
    shutil.copyfile(freeze_manifest_path, protocol_dir / "freeze_manifest.json")
    write_json(
        protocol_dir / "source_lock.json",
        {
            "source_hash": implementation_source_digest(),
            "preregistration_hash": sha256_file(protocol_path),
            "freeze_manifest_digest": sha256_file(freeze_manifest_path),
            "runtime_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "implementation_python_executable": sys.executable,
            },
            "dependency_lock_digest": sha256_file(dependency_lock),
        },
    )
    write_json(
        output_dir / "rng" / "manifest.json",
        {
            "generator": "NumPy PCG64DXSM",
            "public_seed": PUBLIC_SEED,
            "stream_identifiers": {
                "entropy_order": ["public_seed", "purpose_id", "family_id", "timing_id", "cell_id", "replicate_id", "noise_channel_id"],
                "purpose_id_map": PURPOSE_ID,
                "family_id_map": FAMILY_ID,
                "timing_id_map": TIMING_ID,
                "noise_channel_id_map": NOISE_CHANNEL_ID,
            },
            "stream_partitioning": "performance, integrity_fixture and history_metadata are separate purpose streams; arm/policy/mirror identity never enters stream identifiers",
        },
    )


def _contrasts_for_cell(row: dict, utilities: dict, cid: int, weight: float) -> List[dict]:
    out = []
    family = row["family"]
    row_id = row["row_id"]
    first_arm = "informative" if row["audit_channel"] == "informative_vs_placebo" else "pure_noise"
    if row["audit_channel"] == "informative_vs_placebo":
        if ("informative", "audit1_then_commit") in utilities and ("placebo", "audit1_then_commit") in utilities:
            cid_name = "primary_informative_minus_placebo" if row_id == "AT_TARGET_AUDIT1" else "diagnostic_informative_minus_placebo"
            out.append({"contrast_id": cid_name, "value": utilities[("informative", "audit1_then_commit")] - utilities[("placebo", "audit1_then_commit")], "weight": weight, "cell_id": cid})
        if (first_arm, "audit1_then_commit") in utilities and (first_arm, "fixed_S1") in utilities:
            out.append({"contrast_id": "diagnostic_audit1_minus_fixed_same_arm", "value": utilities[(first_arm, "audit1_then_commit")] - utilities[(first_arm, "fixed_S1")], "weight": weight, "cell_id": cid})
        if family == "T" and (first_arm, "audit1_then_commit") in utilities and (first_arm, "pair_abs12_structure_aware") in utilities:
            out.append({"contrast_id": "diagnostic_audit1_minus_pair_abs12_same_arm", "value": utilities[(first_arm, "audit1_then_commit")] - utilities[(first_arm, "pair_abs12_structure_aware")], "weight": weight, "cell_id": cid})
    if family == "T" and (first_arm, "pair_abs12_structure_aware") in utilities and (first_arm, "fixed_S1") in utilities:
        out.append({"contrast_id": "reference_pair_abs12_minus_fixed", "value": utilities[(first_arm, "pair_abs12_structure_aware")] - utilities[(first_arm, "fixed_S1")], "weight": weight, "cell_id": cid})
    return out


def analyze_performance_row(row: dict, episodes_path: Path, paired_handle) -> dict:
    """Order-independent streaming consumption of raw episode evidence.

    Utilities are indexed by their complete episode keys before any paired contrast is
    computed.  Consequently missing or unexpectedly interleaved records cannot be
    silently interpreted as complete cells merely because the file happens to be sorted.
    """
    weight = float(row["cell_weights"])
    expected_blocks = int(row.get("independent_blocks", 8192))
    first_arm = "informative" if row["audit_channel"] == "informative_vs_placebo" else "pure_noise"
    utilities_by_cell: Dict[Tuple[int, int], Dict[Tuple[str, str], float]] = defaultdict(dict)
    seen_episode_keys = set()
    expected_keys = expected_performance_episode_keys(row)
    family_cells = list(cells_for_family(row["family"]))
    expected_cell_ids = [cell_id(row["family"], cell) for cell in family_cells]

    with open(episodes_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("row_id") != row["row_id"]:
                continue
            block = int(rec["block_id"])
            cid = int(rec["cell_id"])
            episode_key = (block, cid, rec["arm"], rec["policy"])
            if episode_key in seen_episode_keys:
                raise ValueError(f"{row['row_id']} has duplicate episode key {episode_key}")
            if episode_key not in expected_keys:
                raise ValueError(f"{row['row_id']} has unexpected episode key {episode_key}")
            seen_episode_keys.add(episode_key)
            utilities_by_cell[(block, cid)][(rec["arm"], rec["policy"])] = float(rec["utility"])

    coverage = key_coverage_status(seen_episode_keys, expected_keys)
    if not coverage["pass"]:
        raise ValueError(f"{row['row_id']} episode coverage mismatch: {coverage}")

    block_values: Dict[str, List[float]] = defaultdict(list)
    reference_block_values: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for block in range(expected_blocks):
        cells_for_contrasts: Dict[str, List[dict]] = defaultdict(list)
        for cell in family_cells:
            cid = cell_id(row["family"], cell)
            current_utilities = utilities_by_cell.get((block, cid), {})
            for (arm, policy), utility in current_utilities.items():
                if arm == first_arm:
                    reference_block_values[(arm, policy)][block] += weight * utility
            for diff in _contrasts_for_cell(row, current_utilities, cid, weight):
                cells_for_contrasts[diff["contrast_id"]].append(diff)
        for contrast_id, cells in sorted(cells_for_contrasts.items()):
            participating = {x["cell_id"] for x in cells}
            required = set(expected_cell_ids)
            if participating != required:
                raise ValueError(
                    f"{row['row_id']}:{contrast_id} block {block} has incomplete cell participation: "
                    f"missing={sorted(required - participating)}, unexpected={sorted(participating - required)}"
                )
            combined = float(sum(x["weight"] * x["value"] for x in cells))
            for cell_diff in sorted(cells, key=lambda x: x["cell_id"]):
                append_jsonl(
                    paired_handle,
                    {
                        "row_id": row["row_id"],
                        "block_id": block,
                        "contrast_id": contrast_id,
                        "cell_id": cell_diff["cell_id"],
                        "D_cell": cell_diff["value"],
                        "D_combined": combined,
                    },
                )
            block_values[contrast_id].append(combined)

    expected_contrast = "primary_informative_minus_placebo" if row["row_id"] == "AT_TARGET_AUDIT1" else "diagnostic_informative_minus_placebo"
    if row["audit_channel"] == "informative_vs_placebo" and len(block_values[expected_contrast]) != expected_blocks:
        raise ValueError(f"{row['row_id']} has incomplete paired contrast coverage")

    contrasts = {}
    for contrast, values in sorted(block_values.items()):
        if len(values) != expected_blocks:
            raise ValueError(f"{row['row_id']}:{contrast} has {len(values)} blocks, expected {expected_blocks}")
        s = paired_summary(values)
        contrasts[contrast] = {
            **asdict(s),
            "n_blocks": s.n,
            "direction": classify_direction(s.ci_low, s.ci_high),
            "magnitude": classify_practical_magnitude(s.ci_low, s.ci_high),
        }

    references = {}
    for (arm, policy), by_block in sorted(reference_block_values.items()):
        if set(by_block) != set(range(expected_blocks)):
            raise ValueError(f"{row['row_id']}:{policy} reference has incomplete block coverage")
        values = [by_block[i] for i in range(expected_blocks)]
        s = paired_summary(values)
        references[policy] = {
            "mean_utility": s.mean,
            "ci_low": s.ci_low,
            "ci_high": s.ci_high,
            "n_blocks": s.n,
        }
    return {
        "row_id": row["row_id"],
        "role": row.get("role"),
        "contrasts": contrasts,
        "references": references,
    }


def analyze_performance_rows(protocol: dict, output_dir: Path) -> dict:
    episodes_path = output_dir / "raw" / "episodes.jsonl"
    paired_path = output_dir / "raw" / "paired_differences.jsonl"
    results = {}
    with open(paired_path, "w", encoding="utf-8", newline="\n") as pf:
        for row in protocol["evaluation_matrix"]:
            if row["row_id"] in {"NSYM_CONTROL", "GEOMETRIC_NOISELESS"}:
                continue
            results[row["row_id"]] = analyze_performance_row(row, episodes_path, pf)
    return results


def write_reference_table(row_results: dict, geometric_result: dict, output_dir: Path) -> None:
    rows = []
    merged = dict(row_results)
    if geometric_result:
        merged["GEOMETRIC_NOISELESS"] = {
            **geometric_result,
            "references": {
                "geometric3_diagnostic": {
                    "mean_utility": sum(x["utility"] for x in geometric_result["records"]) / len(geometric_result["records"]),
                    "ci_low": None,
                    "ci_high": None,
                    "n_blocks": len(geometric_result["records"]),
                }
            },
        }
    for row_id, result in sorted(merged.items()):
        for reference, stats in sorted(result.get("references", {}).items()):
            rows.append(
                {
                    "row_id": row_id,
                    "reference": reference,
                    "mean_utility": stats["mean_utility"],
                    "ci_low": stats["ci_low"],
                    "ci_high": stats["ci_high"],
                    "role": result.get("role"),
                }
            )
    write_csv_rows(
        output_dir / "analysis" / "reference_table.csv",
        ["row_id", "reference", "mean_utility", "ci_low", "ci_high", "role"],
        rows,
    )


def write_contrast_summary(row_results: dict, output_dir: Path) -> dict:
    contrasts = {}
    for row_id, result in sorted(row_results.items()):
        for contrast_id, s in sorted(result.get("contrasts", {}).items()):
            key = f"{row_id}:{contrast_id}"
            contrasts[key] = {
                "contrast_id": key,
                "mean": s["mean"],
                "ci_low": s["ci_low"],
                "ci_high": s["ci_high"],
                "n_blocks": s["n_blocks"],
                "direction": s["direction"],
                "magnitude": s["magnitude"],
            }
    write_json(output_dir / "analysis" / "contrast_summary.json", contrasts)
    return contrasts


def identifiability_report(protocol: dict) -> dict:
    family_potential = {"T": "MIXED", "AT": "AUDIT-ONLY", "N0": "NONE", "NSYM": "OBSERVATIONAL-SYMMETRY"}
    delay = {"target": 3, "slow": 6, "late": None}
    rows = {}
    for row in protocol["evaluation_matrix"]:
        timing = row.get("timing")
        family = row.get("family")
        audit = row.get("audit_channel")
        audit_arrival = delay.get(timing)
        by_policy = {}
        for policy in row.get("policies", []):
            arms = ("informative", "placebo") if audit == "informative_vs_placebo" else ((audit,) if audit == "pure_noise" else ("not_used",))
            by_arm = {}
            for arm in arms:
                applicability = "POLICY"
                if policy == "oracle_best":
                    applicability = "ANALYTIC-NOT-POLICY"
                    first_legal = None
                    first_use = None
                elif timing == "not_applicable":
                    if policy == "geometric3_diagnostic":
                        first_legal = 1
                        first_use = 3
                    else:
                        first_legal = None
                        first_use = None
                elif family == "T":
                    first_legal = 2 if policy == "audit1_then_commit" else 1
                    if policy == "pair_abs12_structure_aware":
                        first_use = 2
                    elif policy == "audit1_then_commit" and arm == "informative":
                        first_use = audit_arrival
                    else:
                        first_use = None
                elif policy == "audit1_then_commit" and arm == "informative" and audit == "informative_vs_placebo":
                    first_legal = audit_arrival
                    first_use = audit_arrival
                else:
                    first_legal = None
                    first_use = None
                by_arm[arm] = {
                    "first_legal_information_time": first_legal,
                    "audit_arrival_time": audit_arrival if policy == "audit1_then_commit" else None,
                    "first_actual_information_use_time": first_use,
                    "scheduled_late_arrival_time": 12 if timing == "late" and policy == "audit1_then_commit" else None,
                    "applicability": applicability,
                }
            by_policy[policy] = by_arm
        rows[row["row_id"]] = {
            "family_potential": family_potential.get(family, "UNKNOWN"),
            "by_policy": by_policy,
        }
    return {
        "family_potential": family_potential,
        "accessible_information_by_condition": {
            "AT_informative_target_or_slow_audit1": "AUDIT-ONLY",
            "AT_placebo": "NONE",
            "AT_late": "NONE",
            "AT_policy_without_audit": "NONE",
            "T_informative_target_or_slow_audit1": "MIXED",
            "T_placebo": "ORDINARY-INFORMATIVE",
            "T_late": "ORDINARY-INFORMATIVE",
            "T_policy_without_audit": "ORDINARY-INFORMATIVE",
            "N0": "NONE",
            "NSYM_without_informative_audit": "OBSERVATIONAL-SYMMETRY",
        },
        "mentor_decision_required": "Boundary between use of an uninformative placebo observation and use of discriminating information remains unresolved; unresolved fields are null rather than newly defined.",
        "rows": rows,
    }


def structural_statuses(row_results: dict, geometric_result: dict) -> dict:
    statuses = {}
    for row_id in ("T_TARGET_ALL", "T_SLOW_ALL", "T_LATE_ALL"):
        s = row_results.get(row_id, {}).get("contrasts", {}).get("reference_pair_abs12_minus_fixed")
        statuses[f"{row_id}:pair_abs12"] = "UNKNOWN" if s is None else pair_abs12_structural_status(s["ci_low"])
    statuses["GEOMETRIC_NOISELESS:geometric3"] = geometric_result.get("structural_status", "UNKNOWN") if geometric_result else "UNKNOWN"
    return statuses


def failure_priority(causes: List[str]) -> str:
    if "LEAKAGE-INVALID" in causes:
        return "LEAKAGE-INVALID"
    if "PROTOCOL-INVALID" in causes:
        return "PROTOCOL-INVALID"
    if "INCONCLUSIVE-HARNESS" in causes:
        return "INCONCLUSIVE-HARNESS"
    return "PASS"


def ensure_finalization_dirs(output_dir: Path) -> None:
    for subdir in ("raw", "analysis", "logs", "manifest", "protocol", "rng"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def json_type_sensitive_equal(actual, expected) -> bool:
    """Recursive equality for JSON-like values that does not collapse bool/int/float types."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(json_type_sensitive_equal(actual[key], expected[key]) for key in expected)
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(json_type_sensitive_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def classification_file_valid(
    path: Path,
    *,
    expected_payload: dict | None = None,
    expected_status: str | None = None,
    failure_causes: List[str] | None = None,
    failure_registry: List[dict] | None = None,
) -> bool:
    """Structural, semantic and type-sensitive classification validation tied to runner state."""
    if not path.exists() or not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    required = {"integrity", "identifiability", "timing", "structural_status", "direction", "magnitude", "failure_causes", "failure_evidence", "artifact_validity"}
    if not isinstance(data, dict) or not required.issubset(data):
        return False
    if not isinstance(data["failure_causes"], list) or not isinstance(data["failure_evidence"], list):
        return False
    artifact_validity = data["artifact_validity"]
    if not isinstance(artifact_validity, dict) or type(artifact_validity.get("analysis_outputs_valid")) is not bool:
        return False

    if expected_status == "COMPLETED":
        if expected_payload is None:
            return False
        if data["integrity"] != "PASS":
            return False
        if artifact_validity["analysis_outputs_valid"] is not True:
            return False
        if data["failure_causes"] != [] or data["failure_evidence"] != []:
            return False
        if not isinstance(data["identifiability"], dict):
            return False
        if not isinstance(data["timing"], dict):
            return False
        if not isinstance(data["structural_status"], dict):
            return False
        if not isinstance(data["direction"], str) or data["direction"] not in {"POSITIVE", "NEGATIVE", "INCONCLUSIVE"}:
            return False
        if not isinstance(data["magnitude"], str) or data["magnitude"] not in {"POSITIVE-PRACTICAL", "NEGATIVE-PRACTICAL", "EVIDENCE-OF-NEGLIGIBLE", "NOT-ESTABLISHED"}:
            return False
    else:
        if artifact_validity["analysis_outputs_valid"] is not False:
            return False
        for key in ("identifiability", "timing", "structural_status", "direction", "magnitude"):
            if data[key] is not None:
                return False
        if not data["failure_causes"]:
            return False
        if expected_status in {"LEAKAGE-INVALID", "PROTOCOL-INVALID", "INCONCLUSIVE-HARNESS"}:
            if data["integrity"] != expected_status:
                return False
        elif expected_status in {"CALIBRATION-FAIL", "CALIBRATION-UNCERTAIN"}:
            if data["integrity"] != "PASS":
                return False

    if failure_causes is not None and not json_type_sensitive_equal(data["failure_causes"], list(failure_causes)):
        return False
    if failure_registry is not None and not json_type_sensitive_equal(data["failure_evidence"], jsonable(failure_registry)):
        return False
    if expected_payload is not None and not json_type_sensitive_equal(data, jsonable(expected_payload)):
        return False
    return True


def run_all(protocol_path: str | Path, output_dir: str | Path, dependency_lock: str | Path | None = None) -> dict:
    """Explicit experiment execution entry point; never called on import."""
    started = utc_now()
    check_numpy_version()
    protocol_path = Path(protocol_path)
    output_dir = Path(output_dir)
    dependency_lock = Path(dependency_lock) if dependency_lock else Path(__file__).resolve().parents[1] / "requirements.lock"
    validate_frozen_inputs(protocol_path, dependency_lock)
    protocol = load_protocol(protocol_path)
    validate_matrix_timing_channels(protocol)
    validate_rng_contract_constants()

    warnings = []
    failure_registry = []
    exit_status = "RUNNING"
    stage = "reserve_output"
    output_reserved = False
    try:
        reserve_exclusive_output_dir(output_dir)
        output_reserved = True
        stage = "create_output_subdirs"
        create_output_subdirs(output_dir)
        stage = "write_protocol_lock"
        write_protocol_and_rng(protocol_path, output_dir, dependency_lock)
        stage = "generate_raw_evidence"
        generated = generate_raw_evidence(protocol, output_dir, failure_registry)
        stage = "integrity_controls"
        integrity = run_integrity_controls(output_dir, failure_registry)
        del integrity  # individual fixture outcomes have already been written and registered

        failure_causes = failure_labels(failure_registry)
        integrity_label = failure_priority(failure_causes)
        stage = "integrity_classification"
        if integrity_label != "PASS":
            classification = {
                "integrity": integrity_label,
                "identifiability": None,
                "timing": None,
                "structural_status": None,
                "direction": None,
                "magnitude": None,
                "failure_causes": failure_causes,
                "failure_evidence": failure_registry,
                "artifact_validity": {"analysis_outputs_valid": False, "reason": "integrity_stop"},
            }
            write_json(output_dir / "analysis" / "classification.json", classification)
            exit_status = integrity_label
        else:
            stage = "performance_analysis"
            row_results = analyze_performance_rows(protocol, output_dir)
            primary = row_results["AT_TARGET_AUDIT1"]["contrasts"]["primary_informative_minus_placebo"]
            calibration = calibration_decision(
                c_hat=primary["mean"], ci_low=primary["ci_low"], ci_high=primary["ci_high"]
            )
            calibration_status = calibration["status"]
            if calibration_status != "CALIBRATION-PASS":
                record_failure(failure_registry, calibration_status, "calibration", {"status": calibration_status})
            write_json(output_dir / "analysis" / "calibration.json", calibration)
            if calibration_status != "CALIBRATION-PASS":
                failure_causes = failure_labels(failure_registry)
                classification = {
                    "integrity": integrity_label,
                    "identifiability": None,
                    "timing": None,
                    "structural_status": None,
                    "direction": None,
                    "magnitude": None,
                    "failure_causes": failure_causes,
                    "failure_evidence": failure_registry,
                    "artifact_validity": {"analysis_outputs_valid": False, "reason": "calibration_not_passed"},
                }
                write_json(output_dir / "analysis" / "classification.json", classification)
                exit_status = calibration_status
            else:
                stage = "post_calibration_outputs"
                geometric_result = generated.get("GEOMETRIC_NOISELESS")
                if geometric_result:
                    write_json(output_dir / "analysis" / "geometric_noiseless.json", {"records": geometric_result["records"]})
                    oracle = {str(rec["cell_id"]): rec["oracle_utility"] for rec in geometric_result["records"]}
                    write_json(output_dir / "analysis" / "oracle_ceiling.json", oracle)
                write_reference_table(row_results, geometric_result, output_dir)
                write_contrast_summary(row_results, output_dir)
                failure_causes = failure_labels(failure_registry)
                classification = {
                    "integrity": integrity_label,
                    "identifiability": identifiability_report(protocol),
                    "timing": {"target": "EARLY", "slow": "SLOW", "late": "LATE", "T ordinary information": "POLICY-DEPENDENT"},
                    "structural_status": structural_statuses(row_results, geometric_result),
                    "direction": primary["direction"],
                    "magnitude": primary["magnitude"],
                    "failure_causes": failure_causes,
                    "failure_evidence": failure_registry,
                    "artifact_validity": {"analysis_outputs_valid": True, "reason": "completed_after_calibration_pass"},
                }
                write_json(output_dir / "analysis" / "classification.json", classification)
                exit_status = "COMPLETED"
    except FileExistsError as exc:
        if stage == "reserve_output":
            raise
        record_failure(failure_registry, "INCONCLUSIVE-HARNESS", stage, {"exception": type(exc).__name__, "message": str(exc)})
        warnings.append(f"{type(exc).__name__}: {exc}")
    except LeakageViolation as exc:
        record_failure(failure_registry, "LEAKAGE-INVALID", stage, {"exception": type(exc).__name__, "message": str(exc)})
        warnings.append(f"{type(exc).__name__}: {exc}")
    except SchemaViolation as exc:
        record_failure(failure_registry, "PROTOCOL-INVALID", stage, {"exception": type(exc).__name__, "message": str(exc)})
        warnings.append(f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        record_failure(failure_registry, "INCONCLUSIVE-HARNESS", stage, {"exception": type(exc).__name__, "message": str(exc)})
        warnings.append(f"{type(exc).__name__}: {exc}")

    failure_causes = failure_labels(failure_registry)
    exit_status = terminal_status(failure_causes, exit_status)

    if not output_reserved:
        return {
            "status": exit_status,
            "failure_causes": failure_causes,
            "failure_evidence": failure_registry,
            "artifact_validity": {"analysis_outputs_valid": False, "reason": "output_not_reserved"},
            "warnings": warnings,
        }

    finalization_error = None
    try:
        ensure_finalization_dirs(output_dir)
        classification_path = output_dir / "analysis" / "classification.json"
        expected_classification = locals().get("classification")
        if not classification_file_valid(
            classification_path,
            expected_payload=expected_classification,
            expected_status=exit_status,
            failure_causes=failure_causes,
            failure_registry=failure_registry,
        ):
            record_failure(
                failure_registry,
                "INCONCLUSIVE-HARNESS",
                "classification_validation",
                {"reason": "missing_or_invalid_classification"},
            )
            failure_causes = failure_labels(failure_registry)
            exit_status = terminal_status(failure_causes, exit_status)
            write_json(
                classification_path,
                invalid_classification_payload(
                    exit_status, failure_causes, failure_registry, "missing_or_invalid_classification_fallback"
                ),
            )

        write_run_log(output_dir, started=started, ended=utc_now(), warnings=warnings, exit_status=exit_status)
        final_status = {
            "status": exit_status,
            "failure_causes": failure_causes,
            "failure_evidence": failure_registry,
            "artifact_validity": {"analysis_outputs_valid": exit_status == "COMPLETED"},
            "warnings": warnings,
        }
        finalize_run(output_dir, final_status)
    except Exception as exc:
        finalization_error = f"{type(exc).__name__}: {exc}"
        warnings.append("finalization_error=" + finalization_error)
        record_failure(failure_registry, "INCONCLUSIVE-HARNESS", "finalization", {"exception": type(exc).__name__, "message": str(exc)})
        failure_causes = failure_labels(failure_registry)
        exit_status = terminal_status(failure_causes, exit_status)
        final_status = {
            "status": exit_status,
            "failure_causes": failure_causes,
            "failure_evidence": failure_registry,
            "artifact_validity": {"analysis_outputs_valid": False, "reason": "finalization_error"},
            "warnings": warnings,
            "finalization_error": finalization_error,
        }
        marker_errors = []
        try:
            write_run_log(output_dir, started=started, ended=utc_now(), warnings=warnings, exit_status=exit_status)
        except Exception as marker_exc:
            marker_errors.append(f"run_log: {type(marker_exc).__name__}: {marker_exc}")
        try:
            write_json(output_dir / "logs" / "run_status.json", final_status)
        except Exception as marker_exc:
            marker_errors.append(f"run_status: {type(marker_exc).__name__}: {marker_exc}")
        try:
            write_json(
                output_dir / "analysis" / "classification.json",
                invalid_classification_payload(exit_status, failure_causes, failure_registry, "finalization_error"),
            )
        except Exception as marker_exc:
            marker_errors.append(f"classification: {type(marker_exc).__name__}: {marker_exc}")
        if marker_errors:
            final_status["status_marker_write_error"] = "; ".join(marker_errors)
    return final_status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen DEV-ST-ID-v2 evaluation explicitly")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dependency-lock", default=None)
    args = parser.parse_args(argv)
    result = run_all(args.protocol, args.output, args.dependency_lock)
    return 0 if result.get("status") == "COMPLETED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
