"""Development-only FMRB-3 integrity and resource check.

Uses only development assets. One or two development assets are treated as
mechanical pseudo-validation programs to exercise interfaces; because these are
public development assets, this is not validation evidence and must not be used
for tuning the frozen protocol.
"""
from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import pandas as pd

from marketzero.fmrb3 import (
    DEVELOPMENT_ASSETS,
    PROTOCOL_VERSION,
    compute_outcome_matrix,
    evaluate_policies,
    load_panel,
    simulate_policies,
)

DATA_DIR = Path("data/fmrb3_crypto")
OUT = Path("artifacts/fmrb3_development_integrity.json")


def frame_digest(df: pd.DataFrame) -> str:
    return sha256(df.to_csv(index=False).encode()).hexdigest()


def json_digest(obj) -> str:
    canon = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return sha256(canon.encode()).hexdigest()


def run(jobs: int = 2) -> dict:
    train_assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
    pseudo_validation = ["NEOUSDT", "AAVEUSDT"]
    symbols = train_assets + pseudo_validation
    st = time.time()
    panel = load_panel(DATA_DIR, symbols)
    outcomes = compute_outcome_matrix(panel, symbols, n_jobs=jobs)
    root = b"development-only-not-validation-root-32b"
    policies_a = simulate_policies(outcomes, pseudo_validation, root)
    policies_b = simulate_policies(outcomes, pseudo_validation, root)
    evaluation_a = evaluate_policies(policies_a, root)
    evaluation_b = evaluate_policies(policies_b, root)
    replay_equal = policies_a.equals(policies_b)
    evaluation_replay_equal = evaluation_a == evaluation_b
    elapsed = time.time() - st
    development_episodes = int(len(outcomes[["asset", "month"]].drop_duplicates()))
    official_computed_episodes = 18 * 59 + 2248
    result = {
        "protocol": PROTOCOL_VERSION,
        "development_only": True,
        "development_episode_count": development_episodes,
        "symbols": symbols,
        "pseudo_validation": pseudo_validation,
        "outcome_rows": int(len(outcomes)),
        "policy_rows": int(len(policies_a)),
        "outcome_digest": frame_digest(outcomes),
        "policy_digest": frame_digest(policies_a),
        "replay_equal": replay_equal,
        "evaluation_digest": json_digest(evaluation_a),
        "evaluation_replay_equal": evaluation_replay_equal,
        "elapsed_seconds": elapsed,
        "seconds_per_asset": elapsed / len(symbols),
        "official_computed_episode_count": official_computed_episodes,
        "projected_official_compute_seconds_at_same_parallelism": elapsed / development_episodes * official_computed_episodes,
        "nonnull_reward_fraction": float(outcomes.reward.notna().mean()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    print(json.dumps(run(args.jobs), indent=2))


if __name__ == "__main__":
    main()
