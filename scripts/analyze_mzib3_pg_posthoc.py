#!/usr/bin/env python3
"""Append-only post-hoc sensitivity analysis for completed MZIB-3 validation.

These diagnostics are not preregistered acceptance criteria and must not alter the
official PASS/FAIL/INCONCLUSIVE decision.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from marketzero.mzib3_pg import bytes_digest, canonical_json, read_evidence

BOOTSTRAP_SEED = 2026122301
BOOTSTRAP_DRAWS = 20000
STRATA = ("low", "medium", "high")
CONTRASTS = {
    "feedback_value_fixed_minus_posterior": ("fixed_geometry", "posterior_geometry"),
    "coupling_ghost_minus_posterior": ("ghost_posterior_geometry", "posterior_geometry"),
    "disagreement_increment_posterior_minus_disagreement": ("posterior_geometry", "posterior_disagreement"),
}


def write_no_overwrite(path: Path, payload: dict):
    if os.path.lexists(path):
        raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(canonical_json(payload) + "\n")
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return bytes_digest(path.read_bytes())


def main():
    evidence = Path("results/mzib3_pg_validation/mzib3_pg_validation_official_v1_evidence.jsonl.gz")
    rows = read_evidence(str(evidence))[1:]
    names = list(CONTRASTS)
    matrix = []
    scales = []
    for row in rows:
        matrix.append([row["arms"][a]["metrics"]["error"] - row["arms"][b]["metrics"]["error"] for a, b in CONTRASTS.values()])
        scales.append(float(row["arms"]["posterior_geometry"]["metrics"]["validation_signal_scale"]))
    matrix = np.asarray(matrix)
    scales = np.asarray(scales)
    stratum = np.asarray([row["stratum"] for row in rows])

    sensitivity = {}
    for label, mask in {
        "signal_scale_ge_0.1": scales >= 0.1,
        "signal_scale_ge_0.2": scales >= 0.2,
    }.items():
        idxs = [np.where((stratum == name) & mask)[0] for name in STRATA]
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        boots = np.empty((BOOTSTRAP_DRAWS, len(names)))
        for draw in range(BOOTSTRAP_DRAWS):
            picks = np.concatenate([rng.choice(ii, len(ii), replace=True) for ii in idxs])
            boots[draw] = matrix[picks].mean(axis=0)
        sensitivity[label] = {"episodes": int(mask.sum())}
        for j, name in enumerate(names):
            sensitivity[label][name] = {
                "mean": float(matrix[mask, j].mean()),
                "lower": float(np.quantile(boots[:, j], 0.025)),
                "upper": float(np.quantile(boots[:, j], 0.975)),
                "note": "post-hoc descriptive stratified bootstrap, not an acceptance criterion",
            }

    scale_weighted = {}
    for j, name in enumerate(names):
        vals = matrix[:, j] * scales
        scale_weighted[name] = {"mean": float(vals.mean()), "median": float(np.median(vals)), "positive_episodes": int((vals > 0).sum())}

    low_mask = scales < 0.1
    low_signal = {"episodes": int(low_mask.sum())}
    for j, name in enumerate(names):
        vals = matrix[low_mask, j]
        low_signal[name] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "pooled_mean_contribution": float(vals.sum() / len(matrix)),
            "positive_episodes": int((vals > 0).sum()),
            "negative_episodes": int((vals < 0).sum()),
        }

    by_model = {}
    for model in sorted({row["true_model"] for row in rows}):
        idx = np.asarray([row["true_model"] == model for row in rows])
        by_model[model] = {"episodes": int(idx.sum())}
        for j, name in enumerate(names):
            vals = matrix[idx, j]
            by_model[model][name] = {"mean": float(vals.mean()), "median": float(np.median(vals)), "positive_episodes": int((vals > 0).sum())}

    payload = {
        "event_type": "mzib3_pg_validation_posthoc_sensitivity",
        "research_only": True,
        "decision_authority": "none; post-hoc diagnostics do not alter the frozen official decision",
        "evidence_sha256": bytes_digest(evidence.read_bytes()),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "sensitivity": sensitivity,
        "scale_weighted_rmse_difference": scale_weighted,
        "lowest_signal_group": low_signal,
        "by_true_model": by_model,
    }
    out = Path("results/mzib3_pg_validation/mzib3_pg_validation_official_v1_posthoc.json")
    digest = write_no_overwrite(out, payload)
    print(json.dumps({"path": str(out), "sha256": digest}, sort_keys=True))


if __name__ == "__main__":
    main()
