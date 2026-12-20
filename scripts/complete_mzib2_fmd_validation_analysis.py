#!/usr/bin/env python3
"""Append-only completion of preregistered MZIB-2 secondary reporting.

The original official analysis artifact is immutable. This script does not rerun
validation and does not change primary decisions; it computes secondary endpoint
intervals that were preregistered but omitted from the frozen implementation.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib2_fmd import ARMS, BOOTSTRAP_ANALYSIS_SEED, BOOTSTRAP_DRAWS, NOISE_STRATA, bytes_digest, canonical_json, episodes_per_stratum, read_evidence, stream_commitment


def write_no_overwrite(path: Path, payload: dict) -> str:
    if os.path.lexists(path):
        raise FileExistsError(path)
    raw = (canonical_json(payload) + "\n").encode()
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return bytes_digest(raw)


def intervals_for_columns(matrix: np.ndarray, names: list[str], strata: list[str]) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(BOOTSTRAP_ANALYSIS_SEED)
    indices = [np.asarray([i for i, st in enumerate(strata) if st == name], dtype=int) for name, _ in NOISE_STRATA]
    boots = np.empty((BOOTSTRAP_DRAWS, matrix.shape[1]))
    for b in range(BOOTSTRAP_DRAWS):
        picks = np.concatenate([rng.choice(inds, size=len(inds), replace=True) for inds in indices])
        boots[b] = np.mean(matrix[picks], axis=0)
    out = {}
    for j, name in enumerate(names):
        col = matrix[:, j]
        out[name] = {
            "mean": float(np.mean(col)),
            "lower": float(np.quantile(boots[:, j], 0.025)),
            "upper": float(np.quantile(boots[:, j], 0.975)),
            "median_episode_value": float(np.median(col)),
            "episodes": int(len(col)),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-root-file", type=Path, required=True, help="private root used only to compute the model-order commitment erratum; never printed")
    parser.add_argument("--validation-root-commitment", required=True, help="published SHA256 commitment for the validation root")
    args = parser.parse_args()
    root = args.validation_root_file.read_text().strip()
    if hashlib.sha256(root.encode()).hexdigest() != args.validation_root_commitment.lower():
        raise PermissionError("validation root does not match the published commitment; refusing to write an irreversible erratum")
    evidence = Path("results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_evidence.jsonl.gz")
    rows = read_evidence(str(evidence))
    episodes = rows[1:]
    strata = [r["stratum"] for r in episodes]

    contrast_specs = [
        ("negative_log_posterior_placebo_minus_outcome", "placebo_discrim", "outcome_discrim", "negative_log_posterior", 1.0),
        ("negative_log_posterior_geometry_minus_outcome", "geometry_v", "outcome_discrim", "negative_log_posterior", 1.0),
        ("top1_correct_outcome_minus_placebo", "outcome_discrim", "placebo_discrim", "top1_correct", 1.0),
        ("top1_correct_outcome_minus_geometry", "outcome_discrim", "geometry_v", "top1_correct", 1.0),
    ]
    cmat = []
    for e in episodes:
        cmat.append([
            (float(e["arms"][a]["metrics"][metric]) - float(e["arms"][b]["metrics"][metric])) * sign
            for _, a, b, metric, sign in contrast_specs
        ])
    contrast_intervals = intervals_for_columns(np.asarray(cmat), [x[0] for x in contrast_specs], strata)

    metric_names = ["true_posterior", "posterior_loss", "negative_log_posterior", "top1_correct"]
    arm_matrix = []
    arm_columns = []
    for arm in ARMS:
        for metric in metric_names:
            arm_columns.append(f"{arm}_{metric}")
    for e in episodes:
        arm_matrix.append([float(e["arms"][arm]["metrics"][metric]) for arm in ARMS for metric in metric_names])
    arm_intervals = intervals_for_columns(np.asarray(arm_matrix), arm_columns, strata)

    original = json.loads(Path("results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_analysis.json").read_text())["analysis"]
    labels = []
    if original["contrast_decisions"]["mechanism_placebo_minus_outcome"] == "PASS" and original["contrast_decisions"]["practical_geometry_minus_outcome"] != "PASS":
        labels.append("MECHANISM_ONLY")
    if original["contrast_decisions"]["practical_geometry_minus_outcome"] == "PASS" and original["contrast_decisions"]["mechanism_placebo_minus_outcome"] != "PASS":
        labels.append("PRACTICAL_UNATTRIBUTED")
    mech = [original["by_stratum"][s]["mechanism_placebo_minus_outcome"]["mean"] for s in ("low", "medium", "high")]
    prac = [original["by_stratum"][s]["practical_geometry_minus_outcome"]["mean"] for s in ("low", "medium", "high")]
    if (min(mech) < 0 < max(mech)) or (min(prac) < 0 < max(prac)) or max(mech) / max(min(mech), 1e-12) > 3 or max(prac) / max(min(prac), 1e-12) > 3:
        labels.append("REGIME_DEPENDENT")

    commitment_counts = {"correct": 0, "episode_indexed_incorrect": 0, "other": 0}
    correct_by_stratum = {}
    for e in episodes:
        episode = int(e["episode"])
        stratum_index = episode // episodes_per_stratum("validation")
        correct = stream_commitment(root, "validation", stratum_index, "model_order", 0)
        incorrect = stream_commitment(root, "validation", episode, "model_order", 0)
        correct_by_stratum[e["stratum"]] = correct
        recorded = e["stream_commitments"]["model_order"]
        if recorded == correct:
            commitment_counts["correct"] += 1
        elif recorded == incorrect:
            commitment_counts["episode_indexed_incorrect"] += 1
        else:
            commitment_counts["other"] += 1

    payload = {
        "event_type": "mzib2_fmd_validation_analysis_erratum",
        "research_only": True,
        "protocol_version": original["protocol_version"],
        "preregistration_sha256": original["preregistration_sha256"],
        "erratum_reason": "The frozen analysis omitted bootstrap intervals for negative log posterior and top-1 correctness and omitted preregistered descriptive labels. Primary evidence, contrasts, decisions, and artifacts are unchanged.",
        "evidence_sha256": "927f888cb9c34309259c9b5487962414a56469da3b81ec00cb1cf6bf317093c1",
        "original_analysis_sha256": "c347f706051689c90964a6ccfa70a7e504b0d1011dd7855f241094f385e2ec49",
        "primary_decision_unchanged": original["decision"],
        "descriptive_labels": labels,
        "secondary_identification_contrast_intervals": contrast_intervals,
        "secondary_arm_metric_intervals": arm_intervals,
        "model_order_commitment_erratum": {
            "explanation": "The archived evidence used the episode index rather than the stratum index in the recorded model_order stream commitment. The actual model assignment stream correctly used the stratum index, so outcomes, balance, metrics, and decisions are unaffected; only the commitment metadata is mislabeled. The original evidence remains immutable.",
            "recorded_commitment_counts": commitment_counts,
            "correct_stream_commitments_by_stratum": correct_by_stratum,
        },
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_analysis_seed": BOOTSTRAP_ANALYSIS_SEED,
    }
    out = Path("results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_analysis_erratum.json")
    sha = write_no_overwrite(out, payload)
    print(json.dumps({"path": str(out), "sha256": sha, "labels": labels}, indent=2))


if __name__ == "__main__":
    main()
