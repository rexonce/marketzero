"""Development-only FMRB-4 integrity and resource check.

Uses only public development equities. Two development equities are mechanically
treated as pseudo-validation programs to exercise interfaces; this is not
validation evidence and must not be used for tuning the frozen protocol.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketzero.fmrb4 import (
    DEVELOPMENT_ASSETS,
    PROTOCOL_VERSION,
    VALIDATION_MONTHS,
    compute_feature_matrices,
    compute_outcome_matrix,
    evaluate_policies,
    load_panel,
    simulate_policies,
    write_json_atomic,
)

DEV_DIR = Path("data/equities")
RAW_CLOSE_PATH = Path("data/fmrb4_rawclose/raw_close.csv.gz")
FIXTURE_DIR = Path("artifacts/fmrb4_development_fixture")
OUT = Path("artifacts/fmrb4_development_integrity.json")
PSEUDO_VALIDATION = ["SLB", "TGT"]


def frame_digest(df: pd.DataFrame) -> str:
    return sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def json_digest(obj) -> str:
    canon = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(canon.encode()).hexdigest()


def make_pseudo_validation_fixture() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for sym in PSEUDO_VALIDATION:
        src = DEV_DIR / f"{sym.lower()}_1d.csv"
        dst = FIXTURE_DIR / f"{sym.lower()}_1d.csv.gz"
        payload = src.read_bytes()
        with open(dst, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
                gz.write(payload)


def run(jobs: int = 4, bootstrap_replicates: int = 500) -> dict:
    make_pseudo_validation_fixture()
    train_assets = [x for x in DEVELOPMENT_ASSETS if x not in PSEUDO_VALIDATION]
    symbols = PSEUDO_VALIDATION + train_assets
    months = [str(x) for x in pd.period_range("2019-01", "2026-11", freq="M")]
    root = b"development-only-not-validation-32b"
    started = time.time()
    panel = load_panel(
        FIXTURE_DIR,
        DEV_DIR,
        PSEUDO_VALIDATION,
        development_assets=train_assets,
        raw_close_path=RAW_CLOSE_PATH,
    )
    load_seconds = time.time() - started

    t = time.time()
    feats = compute_feature_matrices(panel)
    feature_seconds = time.time() - t

    t = time.time()
    outcomes = compute_outcome_matrix(panel, feats, symbols, months, n_jobs=jobs)
    outcome_seconds = time.time() - t

    t = time.time()
    policies_a = simulate_policies(outcomes, PSEUDO_VALIDATION, root, months=VALIDATION_MONTHS)
    policies_b = simulate_policies(outcomes, PSEUDO_VALIDATION, root, months=VALIDATION_MONTHS)
    simulation_seconds = time.time() - t

    t = time.time()
    evaluation_a = evaluate_policies(policies_a, root, replicates=bootstrap_replicates)
    evaluation_b = evaluate_policies(policies_b, root, replicates=bootstrap_replicates)
    evaluation_seconds = time.time() - t

    replay_equal = policies_a.equals(policies_b)
    evaluation_replay_equal = evaluation_a == evaluation_b
    elapsed = time.time() - started
    development_episodes = int(len(outcomes[["asset", "month"]].drop_duplicates()))
    official_assets = 421 + len(DEVELOPMENT_ASSETS)
    official_computed_episodes = official_assets * len(months)
    official_validation_episodes = 421 * len(VALIDATION_MONTHS) - 8
    result = {
        "protocol": PROTOCOL_VERSION,
        "development_only": True,
        "development_episode_count": development_episodes,
        "symbols": symbols,
        "pseudo_validation": PSEUDO_VALIDATION,
        "outcome_rows": int(len(outcomes)),
        "policy_rows": int(len(policies_a)),
        "outcome_digest": frame_digest(outcomes),
        "policy_digest": frame_digest(policies_a),
        "replay_equal": replay_equal,
        "evaluation_digest": json_digest(evaluation_a),
        "evaluation_replay_equal": evaluation_replay_equal,
        "elapsed_seconds": elapsed,
        "load_seconds": load_seconds,
        "feature_seconds": feature_seconds,
        "outcome_seconds": outcome_seconds,
        "simulation_seconds": simulation_seconds,
        "evaluation_seconds": evaluation_seconds,
        "official_computed_episode_count": official_computed_episodes,
        "official_validation_episode_upper_bound_after_quarantine": official_validation_episodes,
        "projected_official_outcome_seconds_at_same_parallelism": outcome_seconds / development_episodes * official_computed_episodes,
        "projected_official_simulation_seconds_linear_memory_scaling": simulation_seconds * (official_computed_episodes / development_episodes),
        "nonnull_baseline_reward_fraction": float(outcomes["lam1p0"].notna().mean()),
        "bootstrap_replicates": bootstrap_replicates,
    }
    write_json_atomic(OUT, result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--bootstrap-replicates", type=int, default=500)
    args = ap.parse_args()
    print(json.dumps(run(args.jobs, args.bootstrap_replicates), indent=2))


if __name__ == "__main__":
    main()
