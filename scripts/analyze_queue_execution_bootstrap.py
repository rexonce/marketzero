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


def moving_block_bootstrap(values: list[dict], score_name: str, threshold: float, block_seconds: float, samples: int, seed: int = 19, max_continuous_start_gap_seconds: float | None = None) -> dict:
    rows = sorted(values, key=lambda row: (int(row["start_ms"]), str(row.get("symbol", "")), str(row.get("side", ""))))
    if not rows:
        return {"error": "no episodes"}
    starts = np.array([int(row["start_ms"]) for row in rows], dtype=np.int64)
    savings = np.array([float(row["execution_savings_vs_taker_bps"]) if row.get("execution_savings_vs_taker_bps") is not None else np.nan for row in rows], dtype=float)
    scores = np.array([float(row.get(f"score_{score_name}", np.nan)) for row in rows], dtype=float)
    selected = scores >= float(threshold)
    if not selected.any():
        return {"error": "threshold selects no test rows"}

    # Group simultaneous buy/sell probes first, then use non-overlapping time
    # blocks inside contiguous capture segments. This preserves cross-side
    # dependence, avoids edge overweighting from overlapping suffixes, and never
    # joins episodes across a capture outage.
    unique_starts = sorted(set(int(x) for x in starts))
    segments = []
    current = [unique_starts[0]]
    if max_continuous_start_gap_seconds is None:
        # Episodes are generated on the validator's fixed sixty-second probe
        # grid. Inferring that grid from observed gaps is not identifiable when
        # consecutive probes are missing, so keep the causal design spacing
        # explicit rather than treating repeated skips as slower sampling.
        probe_grid_ms = 60_000
        max_gap_ms = int(probe_grid_ms * 1.5 + 1_000.0)
        inferred_max_gap_seconds = max_gap_ms / 1000.0
    else:
        max_gap_ms = int(float(max_continuous_start_gap_seconds) * 1000.0)
        inferred_max_gap_seconds = float(max_continuous_start_gap_seconds)
    for ts in unique_starts[1:]:
        if ts - current[-1] <= max_gap_ms:
            current.append(ts)
        else:
            segments.append(current)
            current = [ts]
    segments.append(current)

    blocks = []
    block_ms = int(float(block_seconds) * 1000.0)
    for segment in segments:
        pos = 0
        while pos < len(segment):
            end_time = segment[pos] + block_ms
            end_pos = pos
            while end_pos < len(segment) and segment[end_pos] < end_time:
                end_pos += 1
            times = set(segment[pos:end_pos])
            indices = np.flatnonzero(np.isin(starts, list(times)))
            if len(indices):
                blocks.append(indices)
            pos = end_pos
    if not blocks:
        return {"error": "no usable time blocks"}

    rng = np.random.default_rng(seed)
    means = []
    fill_rates = []
    counts = []
    coverages = []
    for _ in range(int(samples)):
        sample_idx = np.concatenate([blocks[int(rng.integers(0, len(blocks)))] for _ in range(len(blocks))])
        sample_selected = selected[sample_idx]
        if not sample_selected.any():
            continue
        chosen = sample_idx[sample_selected]
        vals = savings[chosen]
        finite = np.isfinite(vals)
        if not finite.any():
            continue
        means.append(float(np.mean(vals[finite])))
        counts.append(int(len(chosen)))
        coverages.append(float(finite.mean()))
        fill_rates.append(float(np.mean([bool(rows[i]["filled"]) for i in chosen])))
    arr = np.array(means, dtype=float)
    informative_blocks = sum(1 for block in blocks if np.isfinite(savings[block[selected[block]]]).any())
    uncertainty_available = informative_blocks >= 2
    selected_indices = np.flatnonzero(selected)
    selected_savings = savings[selected_indices]
    finite_selected = np.isfinite(selected_savings)
    observed = {
        "episodes": int(len(selected_indices)),
        "execution_label_coverage": float(finite_selected.mean()) if len(selected_indices) else 0.0,
        "mean_execution_savings_vs_taker_bps": float(np.mean(selected_savings[finite_selected])) if finite_selected.any() else None,
        "fill_rate": float(np.mean([bool(rows[i]["filled"]) for i in selected_indices])),
    }
    return {
        **observed,
        "score_name": score_name,
        "validation_threshold": float(threshold),
        "block_seconds": float(block_seconds),
        "max_continuous_start_gap_seconds": inferred_max_gap_seconds,
        "bootstrap_samples_requested": int(samples),
        "bootstrap_samples_used": int(len(arr)),
        "mean_ci95_moving_block": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))] if len(arr) and uncertainty_available else None,
        "bootstrap_prob_mean_positive": float(np.mean(arr > 0.0)) if len(arr) and uncertainty_available else None,
        "mean_bootstrap_fill_rate": float(np.mean(fill_rates)) if fill_rates else None,
        "mean_bootstrap_selected_count": float(np.mean(counts)) if counts else None,
        "mean_bootstrap_execution_label_coverage": float(np.mean(coverages)) if coverages else None,
        "time_block_count": int(len(blocks)),
        "informative_time_block_count": int(informative_blocks),
        "uncertainty_available": bool(uncertainty_available),
        "method": "non-overlapping moving-time block bootstrap inside contiguous capture segments; simultaneous side probes remain together and selection threshold remains validation-frozen",
    }


def analyze(episodes_path: Path, validation_path: Path, score_name: str, block_seconds: float, samples: int) -> dict:
    episodes = read_rows(episodes_path)
    if any("split" in row for row in episodes):
        episodes = [row for row in episodes if row.get("split", "test") == "test"]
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
