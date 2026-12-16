"""Dependent block-bootstrap uncertainty for validation-frozen execution policies.

Research only. Episodes overlap by construction, so independent-bootstrap or
normal iid intervals would overstate significance. Moving block resampling is a
minimum honesty layer, not a full stationary model of market microstructure.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def moving_block_bootstrap(values: list[dict], score_name: str, threshold: float, block_seconds: float, samples: int, seed: int = 19) -> dict:
    rows = sorted((row for row in values if row.get("execution_savings_vs_taker_bps") is not None), key=lambda row: row["start_ms"])
    if not rows:
        return {"error": "no finite execution labels"}
    starts = np.array([int(row["start_ms"]) for row in rows], dtype=np.int64)
    savings = np.array([float(row["execution_savings_vs_taker_bps"]) for row in rows], dtype=float)
    scores = np.array([float(row.get(f"score_{score_name}", np.nan)) for row in rows], dtype=float)
    selected = scores >= float(threshold)
    finite_selected = selected & np.isfinite(savings)
    if not finite_selected.any():
        return {"error": "threshold selects no finite test rows"}

    block_ms = int(float(block_seconds) * 1000.0)
    # Precompute moving blocks by time rather than fixed count so capture gaps do
    # not create artificial dependence across long interruptions.
    blocks = []
    for pos, start in enumerate(starts):
        end = int(np.searchsorted(starts, start + block_ms, side="right"))
        if end > pos:
            blocks.append((pos, end))
    if not blocks:
        return {"error": "no usable time blocks"}
    rng = np.random.default_rng(seed)
    n = len(rows)
    means = []
    fill_rates = []
    counts = []
    for _ in range(int(samples)):
        parts = []
        total = 0
        while total < n:
            lo, hi = blocks[int(rng.integers(0, len(blocks)))]
            part = np.arange(lo, hi)
            parts.append(part)
            total += len(part)
        sample_idx = np.concatenate(parts)[:n]
        sample_selected = selected[sample_idx]
        sample_values = savings[sample_idx]
        if not sample_selected.any():
            continue
        vals = sample_values[sample_selected]
        means.append(float(np.mean(vals)))
        counts.append(int(len(vals)))
        fill_rates.append(float(np.mean([bool(rows[i]["filled"]) for i in sample_idx[sample_selected]])))
    observed = {
        "episodes": int(finite_selected.sum()),
        "mean_execution_savings_vs_taker_bps": float(np.mean(savings[finite_selected])),
        "fill_rate": float(np.mean([bool(row["filled"]) for row in np.array(rows, dtype=object)[finite_selected]])),
    }
    arr = np.array(means, dtype=float)
    return {
        **observed,
        "score_name": score_name,
        "validation_threshold": float(threshold),
        "block_seconds": float(block_seconds),
        "bootstrap_samples_requested": int(samples),
        "bootstrap_samples_used": int(len(arr)),
        "mean_ci95_moving_block": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))] if len(arr) else None,
        "bootstrap_prob_mean_positive": float(np.mean(arr > 0.0)) if len(arr) else None,
        "mean_bootstrap_fill_rate": float(np.mean(fill_rates)) if fill_rates else None,
        "mean_bootstrap_selected_count": float(np.mean(counts)) if counts else None,
        "method": "moving block bootstrap over start-time-contiguous episode blocks; selection threshold remains validation-frozen",
    }


def analyze(episodes_path: Path, validation_path: Path, score_name: str, block_seconds: float, samples: int) -> dict:
    episodes = read_rows(episodes_path)
    validation = json.loads(validation_path.read_text())
    policy_name = f"top10_{score_name}"
    matches = [row for row in validation.get("policy", []) if row.get("policy") == policy_name]
    if not matches:
        return {"research_only": True, "error": f"missing validation-frozen policy {policy_name}"}
    threshold = matches[0].get("validation_threshold")
    if threshold is None:
        return {"research_only": True, "error": f"policy {policy_name} lacks validation_threshold"}
    result = moving_block_bootstrap(episodes, score_name, float(threshold), block_seconds, samples)
    return {
        "research_only": True,
        "live_trading_authorized": False,
        "episodes_path": str(episodes_path),
        "validation_path": str(validation_path),
        **result,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--score", default="ridge_execution_savings")
    parser.add_argument("--block-seconds", type=float, default=1200.0)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = analyze(args.episodes, args.validation, args.score, args.block_seconds, args.samples)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
