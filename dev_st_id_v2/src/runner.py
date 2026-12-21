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
from evaluator import (
    InvarianceRecord,
    generate_performance_row,
    iter_noiseless_geometric_episodes,
    iter_nsym_control,
)
from harness import EpisodeResult, behavioral_corruption, simulate_episode
from integrity import SchemaViolation, compare_action_sequences, run_schema_positive_control, validate_placebo_pair
from noise_oracle import (
    FAMILY_ID,
    NOISE_CHANNEL_ID,
    PUBLIC_SEED,
    PURPOSE_ID,
    TIMING_ID,
    check_numpy_version,
    draw_integrity_noise,
    reconstruct_eta,
    reconstruct_placebo_r,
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
    if "numpy==2.2.6" not in lines or any("=" not in x for x in lines):
        raise ValueError("dependency lock is missing exact approved pins")


def prepare_exclusive_output_dir(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory already contains evidence: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("raw", "analysis", "logs", "manifest", "protocol", "rng"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=False)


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


def run_integrity_controls(output_dir: str | Path) -> dict:
    """Run frozen integrity fixtures in independent non-performance streams."""
    output_dir = Path(output_dir)
    records = []

    schema = run_schema_positive_control(example_packet_builder)
    records.append(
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
    records.append(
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
    records.append(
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
    zi_msg = next((a for a in informative_result.audits if a.request_time == 0), None)
    zp_msg = next((a for a in placebo_result.audits if a.request_time == 0), None)
    expected_eta = {
        "stream_id": stream_identifier(purpose="integrity_fixture", family="AT", timing="target", cell=1, replicate=0, noise_channel="shared_audit_eta"),
        "draw_index": 0,
    }
    expected_r = {
        "stream_id": stream_identifier(purpose="integrity_fixture", family="AT", timing="target", cell=1, replicate=0, noise_channel="placebo_R"),
        "draw_index": 0,
    }
    eta = reconstruct_eta(family="AT", timing="target", cell=1, replicate=0, purpose="integrity_fixture")
    r = reconstruct_placebo_r(family="AT", timing="target", cell=1, replicate=0, purpose="integrity_fixture")
    ok = False
    details = {"reason": "missing_audit_message"}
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
    records.append(
        integrity_record(
            "placebo_provenance_control", "integrity-placebo-reconstruction-001", ok,
            details, [] if ok else ["placebo algebraic/provenance fixture failed"],
        )
    )

    with open(output_dir / "raw" / "integrity_controls.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            append_jsonl(f, record)
    return {"all_pass": all(x["pass"] for x in records), "records": records}


class PerformanceRawProcessor:
    def __init__(self, row: dict, handles):
        self.row = row
        self.handles = handles
        self.provenance_failures = 0
        self.invariance_failures = 0
        self.episode_count = 0
        self.blocks_seen = set()

    def process(self) -> dict:
        for item in generate_performance_row(self.row):
            if isinstance(item, EpisodeResult):
                append_jsonl(self.handles["episodes"], episode_record(item))
                if item.block_id < 16:
                    for record in history_records(item):
                        append_jsonl(self.handles["history"], record)
                self.episode_count += 1
                self.blocks_seen.add(item.block_id)
            elif isinstance(item, InvarianceRecord):
                if not item.pre_information_equal or item.visible_inputs_equal is False:
                    self.invariance_failures += 1
                write_invariance_record(self.handles["invariance_writer"], item)
            elif isinstance(item, dict) and item.get("type") == "placebo_provenance_check":
                append_jsonl(self.handles["placebo"], item)
                if not item.get("pass"):
                    self.provenance_failures += 1
        return {
            "row_id": self.row["row_id"],
            "role": self.row.get("role"),
            "episode_count": self.episode_count,
            "blocks_seen": len(self.blocks_seen),
            "provenance_failures": self.provenance_failures,
            "invariance_failures": self.invariance_failures,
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


def process_nsym(row: dict, handles) -> dict:
    total = 0
    mismatches = 0
    input_mismatches = 0
    episode_count = 0
    by_policy = defaultdict(lambda: {"total": 0, "mismatches": 0, "input_mismatches": 0})
    for item in iter_nsym_control(row):
        if isinstance(item, EpisodeResult):
            append_jsonl(handles["episodes"], episode_record(item))
            if item.block_id < 16:
                for record in history_records(item):
                    append_jsonl(handles["history"], record)
            episode_count += 1
            continue
        rec = item
        write_invariance_record(handles["invariance_writer"], rec)
        total += 1
        by_policy[rec.policy]["total"] += 1
        if not rec.matched:
            mismatches += 1
            by_policy[rec.policy]["mismatches"] += 1
        if rec.visible_inputs_equal is False:
            input_mismatches += 1
            by_policy[rec.policy]["input_mismatches"] += 1
    return {
        "row_id": row["row_id"],
        "role": row.get("role"),
        "episode_count": episode_count,
        "total_pairs": total,
        "mismatches": mismatches,
        "visible_input_mismatches": input_mismatches,
        "pass": mismatches == 0 and input_mismatches == 0,
        "by_policy": dict(by_policy),
    }


def process_geometric_raw(row: dict, handles) -> dict:
    records = []
    episode_count = 0
    for episode, record in iter_noiseless_geometric_episodes(row):
        records.append(record)
        append_jsonl(handles["episodes"], episode_record(episode))
        for visible_record in history_records(episode):
            append_jsonl(handles["history"], visible_record)
        episode_count += 1
    return {
        "row_id": row["row_id"],
        "role": row.get("role"),
        "episode_count": episode_count,
        "states": len(records),
        "successes": sum(1 for x in records if x["success"]),
        "pass": all(x["success"] for x in records),
        "structural_status": geometric_structural_status(all(x["success"] for x in records)),
        "records": records,
    }


def generate_raw_evidence(protocol: dict, output_dir: Path) -> dict:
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
                generated[row["row_id"]] = process_nsym(row, handles)
            elif row["row_id"] == "GEOMETRIC_NOISELESS":
                generated[row["row_id"]] = process_geometric_raw(row, handles)
            else:
                generated[row["row_id"]] = PerformanceRawProcessor(row, handles).process()
    return generated


def implementation_source_digest() -> str:
    src_dir = Path(__file__).resolve().parent
    entries = []
    for path in sorted(src_dir.glob("*.py")):
        entries.append({"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return canonical_digest(entries)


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
    weight = float(row["cell_weights"])
    expected_blocks = int(row.get("independent_blocks", 8192))
    first_arm = "informative" if row["audit_channel"] == "informative_vs_placebo" else "pure_noise"
    block_values: Dict[str, List[float]] = defaultdict(list)
    reference_block_values: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    blocks_seen = set()
    current_key = None
    current_utilities = {}
    current_block = None
    block_contrast_cells: Dict[str, List[dict]] = defaultdict(list)

    def flush_block(block: int) -> None:
        for contrast_id, cells in sorted(block_contrast_cells.items()):
            combined = float(sum(x["weight"] * x["value"] for x in cells))
            for cell_diff in cells:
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
        block_contrast_cells.clear()

    def flush_cell() -> None:
        nonlocal current_key, current_utilities
        if current_key is None:
            return
        block, cid = current_key
        for (arm, policy), utility in current_utilities.items():
            if arm == first_arm:
                reference_block_values[(arm, policy)][block] += weight * utility
        for diff in _contrasts_for_cell(row, current_utilities, cid, weight):
            block_contrast_cells[diff["contrast_id"]].append(diff)
        current_key = None
        current_utilities = {}

    with open(episodes_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("row_id") != row["row_id"]:
                continue
            key = (int(rec["block_id"]), int(rec["cell_id"]))
            if current_key is not None and key != current_key:
                flush_cell()
            if current_block is not None and key[0] != current_block:
                flush_block(current_block)
            current_key = key
            current_block = key[0]
            blocks_seen.add(key[0])
            current_utilities[(rec["arm"], rec["policy"])] = float(rec["utility"])
    flush_cell()
    if current_block is not None:
        flush_block(current_block)

    if blocks_seen != set(range(expected_blocks)):
        raise ValueError(f"{row['row_id']} has incomplete block coverage")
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
                if family == "T":
                    first_legal = 2 if policy == "audit1_then_commit" else 1
                elif policy == "audit1_then_commit" and arm == "informative" and audit == "informative_vs_placebo":
                    first_legal = audit_arrival
                else:
                    first_legal = None
                if policy == "pair_abs12_structure_aware" and family == "T":
                    first_use = 2
                elif policy == "audit1_then_commit" and arm == "informative":
                    first_use = audit_arrival
                else:
                    first_use = None
                by_arm[arm] = {
                    "first_legal_information_time": first_legal,
                    "audit_arrival_time": audit_arrival if policy == "audit1_then_commit" else None,
                    "first_actual_information_use_time": first_use,
                    "scheduled_late_arrival_time": 12 if timing == "late" and policy == "audit1_then_commit" else None,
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


def run_all(protocol_path: str | Path, output_dir: str | Path, dependency_lock: str | Path | None = None) -> dict:
    """Explicit experiment execution entry point; never called on import."""
    started = utc_now()
    check_numpy_version()
    protocol_path = Path(protocol_path)
    output_dir = Path(output_dir)
    dependency_lock = Path(dependency_lock) if dependency_lock else Path(__file__).resolve().parents[1] / "requirements.lock"
    validate_frozen_inputs(protocol_path, dependency_lock)
    prepare_exclusive_output_dir(output_dir)
    protocol = load_protocol(protocol_path)
    write_protocol_and_rng(protocol_path, output_dir, dependency_lock)

    warnings = []
    failure_causes: List[str] = []
    exit_status = "RUNNING"
    ended = None
    try:
        generated = generate_raw_evidence(protocol, output_dir)
        integrity = run_integrity_controls(output_dir)

        for record in integrity["records"]:
            if not record["pass"]:
                if record["control_id"] == "placebo_provenance_control":
                    append_unique(failure_causes, "PROTOCOL-INVALID")
                else:
                    append_unique(failure_causes, "INCONCLUSIVE-HARNESS")

        provenance_failures = sum(int(x.get("provenance_failures", 0)) for x in generated.values())
        invariance_failures = sum(int(x.get("invariance_failures", 0)) for x in generated.values())
        nsym_pass = generated["NSYM_CONTROL"]["pass"]
        if provenance_failures:
            append_unique(failure_causes, "PROTOCOL-INVALID")
        if invariance_failures or not nsym_pass:
            append_unique(failure_causes, "INCONCLUSIVE-HARNESS")
        integrity_label = failure_priority(failure_causes)

        if integrity_label != "PASS":
            classification = {
                "integrity": integrity_label,
                "identifiability": None,
                "timing": None,
                "structural_status": None,
                "direction": None,
                "magnitude": None,
                "failure_causes": failure_causes,
            }
            write_json(output_dir / "analysis" / "classification.json", classification)
            exit_status = integrity_label
        else:
            row_results = analyze_performance_rows(protocol, output_dir)
            primary = row_results["AT_TARGET_AUDIT1"]["contrasts"]["primary_informative_minus_placebo"]
            calibration = calibration_decision(
                c_hat=primary["mean"], ci_low=primary["ci_low"], ci_high=primary["ci_high"]
            )
            write_json(output_dir / "analysis" / "calibration.json", calibration)
            calibration_status = calibration["status"]
            if calibration_status != "CALIBRATION-PASS":
                append_unique(failure_causes, calibration_status)
                classification = {
                    "integrity": integrity_label,
                    "identifiability": None,
                    "timing": None,
                    "structural_status": None,
                    "direction": None,
                    "magnitude": None,
                    "failure_causes": failure_causes,
                }
                write_json(output_dir / "analysis" / "classification.json", classification)
                exit_status = calibration_status
            else:
                geometric_result = generated.get("GEOMETRIC_NOISELESS")
                if geometric_result:
                    write_json(output_dir / "analysis" / "geometric_noiseless.json", {"records": geometric_result["records"]})
                    oracle = {str(rec["cell_id"]): rec["oracle_utility"] for rec in geometric_result["records"]}
                    write_json(output_dir / "analysis" / "oracle_ceiling.json", oracle)
                write_reference_table(row_results, geometric_result, output_dir)
                write_contrast_summary(row_results, output_dir)
                classification = {
                    "integrity": integrity_label,
                    "identifiability": identifiability_report(protocol),
                    "timing": {"target": "EARLY", "slow": "SLOW", "late": "LATE", "T ordinary information": "POLICY-DEPENDENT"},
                    "structural_status": structural_statuses(row_results, geometric_result),
                    "direction": primary["direction"],
                    "magnitude": primary["magnitude"],
                    "failure_causes": failure_causes,
                }
                write_json(output_dir / "analysis" / "classification.json", classification)
                exit_status = "COMPLETED"
    except LeakageViolation as exc:
        append_unique(failure_causes, "LEAKAGE-INVALID")
        exit_status = "LEAKAGE-INVALID"
        warnings.append(f"{type(exc).__name__}: {exc}")
    except SchemaViolation as exc:
        append_unique(failure_causes, "PROTOCOL-INVALID")
        exit_status = "PROTOCOL-INVALID"
        warnings.append(f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        append_unique(failure_causes, "INCONCLUSIVE-HARNESS")
        exit_status = "INCONCLUSIVE-HARNESS"
        warnings.append(f"{type(exc).__name__}: {exc}")

    ended = utc_now()
    with open(output_dir / "logs" / "run.log", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"start_time={started}\nend_time={ended}\n")
        f.write("versions=" + json.dumps({"python": platform.python_version(), "numpy": np.__version__}, sort_keys=True) + "\n")
        f.write("warnings=" + json.dumps(warnings, ensure_ascii=False) + "\n")
        f.write(f"exit_status={exit_status}\n")
    final_status = {"status": exit_status, "failure_causes": failure_causes, "warnings": warnings}
    finalize_run(output_dir, final_status)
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
