"""Explicit runner for the frozen DEV-ST-ID-v2 evaluation.

Importing this module has no experiment side effects.  run_all(...) is the only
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
    BlockDifference,
    CellDifference,
    InvarianceRecord,
    iter_noiseless_geometric_episodes,
    iter_nsym_control,
    iter_performance_row,
)
from harness import EpisodeResult, behavioral_corruption, simulate_episode
from integrity import compare_action_sequences, run_schema_positive_control, validate_placebo_pair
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
)
from statistics import (
    calibration_decision,
    classify_direction,
    classify_practical_magnitude,
    geometric_structural_status,
    pair_abs12_structural_status,
    paired_summary,
)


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

    # Validator-only reconstruction fixture using actual harness-recorded audit
    # messages in the independent integrity stream.
    eta = reconstruct_eta(family="AT", timing="target", cell=1, replicate=0, purpose="integrity_fixture")
    r = reconstruct_placebo_r(family="AT", timing="target", cell=1, replicate=0, purpose="integrity_fixture")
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
    zi = next((a.z for a in informative_result.audits if a.request_time == 0), None)
    zp = next((a.z for a in placebo_result.audits if a.request_time == 0), None)
    reconstructed_zi = 0.6 * hidden.s_m + eta
    reconstructed_zp = 0.6 * r + eta
    ok, details = validate_placebo_pair(
        z_informative=zi,
        z_placebo=zp,
        s_m=hidden.s_m,
        placebo_r=r,
        shared_eta=True,
        eta_provenance_informative={"stream_id": noise.provenance["eta_stream_id"], "draw_index": 0},
        eta_provenance_placebo={"stream_id": noise.provenance["eta_stream_id"], "draw_index": 0},
        r_provenance={"stream_id": noise.provenance["r_stream_id"], "draw_index": 0},
        reconstructed_z_informative=reconstructed_zi,
        reconstructed_z_placebo=reconstructed_zp,
    )
    records.append(
        integrity_record(
            "placebo_provenance_control", "integrity-placebo-reconstruction-001", ok,
            details, [] if ok else ["placebo algebraic/provenance fixture failed"],
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw" / "integrity_controls.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            append_jsonl(f, record)
    return {"all_pass": all(x["pass"] for x in records), "records": records}


class PerformanceRowProcessor:
    def __init__(self, row: dict, handles):
        self.row = row
        self.handles = handles
        self.weight = float(row["cell_weights"])
        self.block_values: Dict[str, List[float]] = defaultdict(list)
        self.cell_buffer: Dict[Tuple[int, str], List[CellDifference]] = defaultdict(list)
        self.utility_sums: Dict[Tuple[int, str, str], float] = defaultdict(float)
        self.reference_values: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        self.current_block = None
        self.provenance_failures = 0
        self.invariance_failures = 0
        self.episode_count = 0

    def flush_reference_block(self, block: int) -> None:
        for (b, arm, policy), value in sorted(self.utility_sums.items()):
            if b == block:
                self.reference_values[(arm, policy)].append(float(value))
        for key in [k for k in self.utility_sums if k[0] == block]:
            del self.utility_sums[key]

    def process(self):
        for item in iter_performance_row(self.row):
            if isinstance(item, EpisodeResult):
                if self.current_block is None:
                    self.current_block = item.block_id
                elif item.block_id != self.current_block:
                    self.flush_reference_block(self.current_block)
                    self.current_block = item.block_id
                append_jsonl(self.handles["episodes"], episode_record(item))
                if item.block_id < 16:
                    for record in history_records(item):
                        append_jsonl(self.handles["history"], record)
                self.episode_count += 1
                self.utility_sums[(item.block_id, item.arm, item.policy)] += self.weight * item.utility
            elif isinstance(item, InvarianceRecord):
                if not item.pre_information_equal:
                    self.invariance_failures += 1
                self.handles["invariance_writer"].writerow(
                    {
                        "row_id": item.row_id,
                        "pair_id": item.pair_id,
                        "first_information_time": item.first_information_time,
                        "mismatch_time": item.mismatch_time,
                        "pre_information_equal": item.pre_information_equal,
                        "post_information_divergence": item.post_information_divergence,
                        "policy": item.policy,
                    }
                )
            elif isinstance(item, CellDifference):
                self.cell_buffer[(item.block_id, item.contrast_id)].append(item)
            elif isinstance(item, BlockDifference):
                for cell_diff in self.cell_buffer.pop((item.block_id, item.contrast_id), []):
                    append_jsonl(
                        self.handles["paired"],
                        {
                            "row_id": item.row_id,
                            "block_id": item.block_id,
                            "contrast_id": item.contrast_id,
                            "cell_id": cell_diff.cell_id,
                            "D_cell": cell_diff.value,
                            "D_combined": item.value,
                        },
                    )
                self.block_values[item.contrast_id].append(float(item.value))
            elif isinstance(item, dict) and item.get("type") == "placebo_provenance_check":
                append_jsonl(self.handles["placebo"], item)
                if not item.get("pass"):
                    self.provenance_failures += 1
        if self.current_block is not None:
            self.flush_reference_block(self.current_block)
        return self.summaries()

    def summaries(self) -> dict:
        out = {}
        expected_blocks = int(self.row.get("independent_blocks", 8192))
        first_arm = "informative" if self.row["audit_channel"] == "informative_vs_placebo" else "pure_noise"
        for contrast, values in sorted(self.block_values.items()):
            if len(values) != expected_blocks:
                raise ValueError(f"{self.row['row_id']}:{contrast} has {len(values)} blocks, expected {expected_blocks}")
            s = paired_summary(values)
            out[contrast] = {
                **asdict(s),
                "n_blocks": s.n,
                "direction": classify_direction(s.ci_low, s.ci_high),
                "magnitude": classify_practical_magnitude(s.ci_low, s.ci_high),
            }
        references = {}
        for (arm, policy), values in sorted(self.reference_values.items()):
            if arm != first_arm:
                continue
            if len(values) != expected_blocks:
                raise ValueError(f"{self.row['row_id']}:{policy} reference has {len(values)} blocks, expected {expected_blocks}")
            if len(values) >= 2:
                s = paired_summary(values)
                references[policy] = {
                    "mean_utility": s.mean,
                    "ci_low": s.ci_low,
                    "ci_high": s.ci_high,
                    "n_blocks": s.n,
                }
        return {
            "row_id": self.row["row_id"],
            "role": self.row.get("role"),
            "episode_count": self.episode_count,
            "provenance_failures": self.provenance_failures,
            "invariance_failures": self.invariance_failures,
            "contrasts": out,
            "references": references,
        }


def implementation_source_digest() -> str:
    src_dir = Path(__file__).resolve().parent
    entries = []
    for path in sorted(src_dir.glob("*.py")):
        entries.append({"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return canonical_digest(entries)


def write_protocol_and_rng(protocol_path: Path, output_dir: Path, dependency_lock: Path) -> None:
    protocol_dir = output_dir / "protocol"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(protocol_path, protocol_dir / "preregistration.json")
    source_hash = sha256_file(protocol_path)
    freeze_manifest_path = protocol_path.parent / "freeze_manifest.json"
    freeze_manifest_digest = None
    if freeze_manifest_path.exists():
        shutil.copyfile(freeze_manifest_path, protocol_dir / "freeze_manifest.json")
        freeze_manifest_digest = sha256_file(freeze_manifest_path)
    dependency_digest = sha256_file(dependency_lock) if dependency_lock.exists() else None
    write_json(
        protocol_dir / "source_lock.json",
        {
            "source_hash": implementation_source_digest(),
            "preregistration_hash": source_hash,
            "freeze_manifest_digest": freeze_manifest_digest,
            "runtime_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "implementation_python_executable": sys.executable,
            },
            "dependency_lock_digest": dependency_digest,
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


def process_nsym(row: dict, output_dir: Path, handles) -> dict:
    total = 0
    mismatches = 0
    episode_count = 0
    by_policy = defaultdict(lambda: {"total": 0, "mismatches": 0})
    invariance_writer = handles["invariance_writer"]
    for item in iter_nsym_control(row):
        if isinstance(item, EpisodeResult):
            append_jsonl(handles["episodes"], episode_record(item))
            if item.block_id < 16:
                for record in history_records(item):
                    append_jsonl(handles["history"], record)
            episode_count += 1
            continue
        rec = item
        invariance_writer.writerow(
            {
                "row_id": rec.row_id,
                "pair_id": rec.pair_id,
                "first_information_time": rec.first_information_time,
                "mismatch_time": rec.mismatch_time,
                "pre_information_equal": rec.pre_information_equal,
                "post_information_divergence": rec.post_information_divergence,
                "policy": rec.policy,
            }
        )
        total += 1
        by_policy[rec.policy]["total"] += 1
        if not rec.matched:
            mismatches += 1
            by_policy[rec.policy]["mismatches"] += 1
    return {
        "row_id": row["row_id"],
        "role": row.get("role"),
        "episode_count": episode_count,
        "total_pairs": total,
        "mismatches": mismatches,
        "pass": mismatches == 0,
        "by_policy": dict(by_policy),
    }


def process_geometric(row: dict, output_dir: Path, handles) -> dict:
    records = []
    for episode, record in iter_noiseless_geometric_episodes(row):
        records.append(record)
        append_jsonl(handles["episodes"], episode_record(episode))
        for visible_record in history_records(episode):
            append_jsonl(handles["history"], visible_record)
    return {
        "row_id": row["row_id"],
        "states": len(records),
        "successes": sum(1 for x in records if x["success"]),
        "pass": all(x["success"] for x in records),
        "structural_status": geometric_structural_status(all(x["success"] for x in records)),
        "records": records,
        "references": {
            "geometric3_diagnostic": {
                "mean_utility": sum(x["utility"] for x in records) / len(records),
                "ci_low": None,
                "ci_high": None,
                "n_blocks": len(records),
            }
        },
    }


def write_reference_table(row_results: dict, output_dir: Path) -> None:
    rows = []
    for row_id, result in sorted(row_results.items()):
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
        arrival = delay.get(timing)
        if family == "T":
            first_legal = 1
        elif family == "NSYM":
            first_legal = 1
        elif audit == "informative_vs_placebo":
            first_legal = arrival
        else:
            first_legal = None
        first_use = "POLICY-DEPENDENT"
        rows[row["row_id"]] = {
            "family_potential": family_potential.get(family, "UNKNOWN"),
            "first_legal_information_time": first_legal,
            "audit_arrival_time": arrival,
            "first_actual_information_use_time": first_use,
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
        "rows": rows,
    }


def structural_statuses(row_results: dict) -> dict:
    statuses = {}
    for row_id in ("T_TARGET_ALL", "T_SLOW_ALL", "T_LATE_ALL"):
        s = row_results.get(row_id, {}).get("contrasts", {}).get("reference_pair_abs12_minus_fixed")
        if s is None:
            statuses[f"{row_id}:pair_abs12"] = "UNKNOWN"
        else:
            statuses[f"{row_id}:pair_abs12"] = pair_abs12_structural_status(s["ci_low"])
    geom = row_results.get("GEOMETRIC_NOISELESS")
    statuses["GEOMETRIC_NOISELESS:geometric3"] = geom.get("structural_status", "UNKNOWN") if geom else "UNKNOWN"
    return statuses


def run_all(protocol_path: str | Path, output_dir: str | Path, dependency_lock: str | Path | None = None) -> dict:
    """Explicit experiment execution entry point; never called on import."""
    started = utc_now()
    check_numpy_version()
    protocol_path = Path(protocol_path)
    output_dir = Path(output_dir)
    dependency_lock = Path(dependency_lock) if dependency_lock else Path(__file__).resolve().parents[1] / "requirements.lock"
    protocol = load_protocol(protocol_path)
    for subdir in ("raw", "analysis", "logs", "manifest", "protocol", "rng"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    write_protocol_and_rng(protocol_path, output_dir, dependency_lock)

    warnings = []
    failure_causes = []
    row_results = {}
    exit_status = "RUNNING"
    try:
        episodes_path = output_dir / "raw" / "episodes.jsonl"
        paired_path = output_dir / "raw" / "paired_differences.jsonl"
        history_path = output_dir / "raw" / "history_subsample.jsonl"
        placebo_path = output_dir / "raw" / "placebo_provenance.jsonl"
        invariance_path = output_dir / "raw" / "invariance.csv"
        with open(episodes_path, "w", encoding="utf-8", newline="\n") as ef, \
             open(paired_path, "w", encoding="utf-8", newline="\n") as pf, \
             open(history_path, "w", encoding="utf-8", newline="\n") as hf, \
             open(placebo_path, "w", encoding="utf-8", newline="\n") as ppf, \
             open(invariance_path, "w", encoding="utf-8", newline="") as ivf:
            invariance_writer = csv.DictWriter(ivf, fieldnames=INVARIANCE_FIELDNAMES, lineterminator="\n")
            invariance_writer.writeheader()
            handles = {"episodes": ef, "paired": pf, "history": hf, "placebo": ppf, "invariance_writer": invariance_writer}
            for row in protocol["evaluation_matrix"]:
                if row["row_id"] == "NSYM_CONTROL":
                    row_results[row["row_id"]] = process_nsym(row, output_dir, handles)
                elif row["row_id"] == "GEOMETRIC_NOISELESS":
                    row_results[row["row_id"]] = process_geometric(row, output_dir, handles)
                else:
                    row_results[row["row_id"]] = PerformanceRowProcessor(row, handles).process()

        integrity = run_integrity_controls(output_dir)
        if not integrity["all_pass"]:
            placebo_failed = any(
                (not x["pass"]) and x["control_id"] == "placebo_provenance_control"
                for x in integrity["records"]
            )
            initial_label = "PROTOCOL-INVALID" if placebo_failed else "INCONCLUSIVE-HARNESS"
            failure_causes.append(initial_label)
            classification = {
                "integrity": initial_label,
                "identifiability": None,
                "timing": None,
                "structural_status": None,
                "direction": None,
                "magnitude": None,
                "failure_causes": failure_causes,
            }
            write_json(output_dir / "analysis" / "classification.json", classification)
            exit_status = initial_label
            ended = utc_now()
            with open(output_dir / "logs" / "run.log", "w", encoding="utf-8", newline="\n") as f:
                f.write(f"start_time={started}\nend_time={ended}\n")
                f.write("versions=" + json.dumps({"python": platform.python_version(), "numpy": np.__version__}, sort_keys=True) + "\n")
                f.write("warnings=[]\n")
                f.write(f"exit_status={exit_status}\n")
            final_status = {"status": exit_status, "failure_causes": failure_causes, "warnings": warnings}
            finalize_run(output_dir, final_status)
            return final_status

        provenance_failures = sum(int(x.get("provenance_failures", 0)) for x in row_results.values())
        invariance_failures = sum(int(x.get("invariance_failures", 0)) for x in row_results.values())
        nsym_pass = row_results["NSYM_CONTROL"]["pass"]
        if provenance_failures:
            failure_causes.append("PROTOCOL-INVALID")
        if invariance_failures or not nsym_pass:
            failure_causes.append("INCONCLUSIVE-HARNESS")

        if provenance_failures:
            integrity_label = "PROTOCOL-INVALID"
        elif invariance_failures or not nsym_pass:
            integrity_label = "INCONCLUSIVE-HARNESS"
        else:
            integrity_label = "PASS"

        if integrity_label != "PASS":
            classification = {
                "integrity": integrity_label,
                "identifiability": identifiability_report(protocol),
                "timing": {"target": "EARLY", "slow": "SLOW", "late": "LATE", "T ordinary information": "POLICY-DEPENDENT"},
                "structural_status": None,
                "direction": None,
                "magnitude": None,
                "failure_causes": failure_causes,
            }
            write_json(output_dir / "analysis" / "classification.json", classification)
            exit_status = integrity_label
            ended = utc_now()
            with open(output_dir / "logs" / "run.log", "w", encoding="utf-8", newline="\n") as f:
                f.write(f"start_time={started}\nend_time={ended}\n")
                f.write("versions=" + json.dumps({"python": platform.python_version(), "numpy": np.__version__}, sort_keys=True) + "\n")
                f.write("warnings=[]\n")
                f.write(f"exit_status={exit_status}\n")
            final_status = {"status": exit_status, "failure_causes": failure_causes, "warnings": warnings}
            finalize_run(output_dir, final_status)
            return final_status

        geometric_result = row_results.get("GEOMETRIC_NOISELESS")
        if geometric_result:
            write_json(output_dir / "analysis" / "geometric_noiseless.json", {"records": geometric_result["records"]})
            oracle = {str(rec["cell_id"]): rec["oracle_utility"] for rec in geometric_result["records"]}
            write_json(output_dir / "analysis" / "oracle_ceiling.json", oracle)

        write_reference_table(row_results, output_dir)
        write_contrast_summary(row_results, output_dir)

        primary = row_results["AT_TARGET_AUDIT1"]["contrasts"]["primary_informative_minus_placebo"]
        calibration = calibration_decision(
            c_hat=primary["mean"], ci_low=primary["ci_low"], ci_high=primary["ci_high"]
        )
        write_json(output_dir / "analysis" / "calibration.json", calibration)

        calibration_status = calibration["status"]
        if calibration_status in {"CALIBRATION-FAIL", "CALIBRATION-UNCERTAIN"}:
            failure_causes.append(calibration_status)
            final_direction = None
            final_magnitude = None
        else:
            final_direction = primary["direction"]
            final_magnitude = primary["magnitude"]

        classification = {
            "integrity": integrity_label,
            "identifiability": identifiability_report(protocol),
            "timing": {"target": "EARLY", "slow": "SLOW", "late": "LATE", "T ordinary information": "POLICY-DEPENDENT"},
            "structural_status": structural_statuses(row_results),
            "direction": final_direction,
            "magnitude": final_magnitude,
            "failure_causes": failure_causes,
        }
        write_json(output_dir / "analysis" / "classification.json", classification)

        if calibration_status != "CALIBRATION-PASS":
            exit_status = calibration_status
        else:
            exit_status = "COMPLETED"

    except Exception as exc:
        failure_causes.append("INCONCLUSIVE-HARNESS")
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
