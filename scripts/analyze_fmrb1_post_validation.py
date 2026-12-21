"""Post-hoc diagnostics for the archived FMRB-1 validation.

This script is analysis-only. It must not be used to tune or rerun the frozen
FMRB-1 validation. Pass --root-file only to reproduce placebo score diagnostics;
the private root itself is never printed or written.
"""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from marketzero.fmrb1 import (
    ACTIONS,
    DEVELOPMENT_ASSETS,
    VALIDATION_MONTHS,
    compute_feature_matrices,
    context_scores,
    load_panel,
    month_positions,
    pipeline_predictions,
    spearman_ic,
)


def persistence_and_power(out: pd.DataFrame, pol: pd.DataFrame) -> dict:
    val_assets = sorted(pol.asset.unique())
    months = sorted(pol.month.unique())
    persistence = []
    sub = out[out.asset.isin(val_assets)]
    for (_asset, _action), g in sub.groupby(["asset", "action"]):
        s = g.set_index("month").reindex(months).reward.to_numpy(dtype=float)
        x, y = s[:-1], s[1:]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 5 and x[ok].std() and y[ok].std():
            persistence.append(float(np.corrcoef(x[ok], y[ok])[0, 1]))

    wide = sub.pivot_table(index=["asset", "month"], columns="action", values="reward")
    winners = wide.idxmax(axis=1)
    repeat = []
    winner_rows = []
    for asset in val_assets:
        w = wide.loc[asset].sort_index()
        arr = list(w.iterrows())
        for i, (_month, row) in enumerate(arr[:-1]):
            winner = row.idxmax()
            nxt = arr[i + 1][1]
            repeat.append(winner == arr[i + 1][1].idxmax())
            winner_rows.append({
                "winner_reward_current": float(row[winner]),
                "winner_reward_next": float(nxt[winner]),
                "rev18_next": float(nxt["simple_rev18"]),
                "best_next": float(nxt.max()),
            })
    winners_df = pd.DataFrame(winner_rows)

    def paired(a: str, b: str) -> pd.Series:
        x = pol[pol.policy == a][["asset", "month", "reward"]].rename(columns={"reward": "a"})
        y = pol[pol.policy == b][["asset", "month", "reward"]].rename(columns={"reward": "b"})
        d = x.merge(y, on=["asset", "month"])
        return d.a - d.b

    power = {}
    for name, a, b in [
        ("C1", "transfer_contextual", "fixed_rev18"),
        ("C2", "transfer_contextual", "within_recent6"),
        ("C3", "transfer_contextual", "static_contextual"),
        ("C4", "transfer_contextual", "placebo_context"),
    ]:
        d = paired(a, b)
        sd = float(d.std())
        power[name] = {
            "diff_sd": sd,
            "naive_iid_se": float(sd / np.sqrt(len(d))),
            "naive_n_for_half_margin_ci": float((1.96 * sd / 0.0025) ** 2),
            "episodes": int(len(d)),
        }

    year_means = {}
    scored = sub[sub.month.isin(months)].copy()
    scored["year"] = scored.month.str[:4]
    for year, g in scored.groupby("year"):
        year_means[str(year)] = {str(a): float(v) for a, v in g.groupby("action").reward.mean().items()}

    return {
        "action_mean_by_year": year_means,
        "within_asset_action_lag1_reward_corr": {
            "mean": float(np.mean(persistence)),
            "median": float(np.median(persistence)),
            "q10": float(np.quantile(persistence, 0.1)),
            "q90": float(np.quantile(persistence, 0.9)),
            "n": len(persistence),
        },
        "oracle_winner_repeat_rate": {
            "mean": float(np.mean(repeat)),
            "uniform_expected": 1 / len(ACTIONS),
            "n": len(repeat),
        },
        "oracle_winner_curse": {
            "winner_current_mean": float(winners_df.winner_reward_current.mean()),
            "same_action_next_mean": float(winners_df.winner_reward_next.mean()),
            "rev18_next_mean": float(winners_df.rev18_next.mean()),
            "best_next_mean": float(winners_df.best_next.mean()),
            "winner_minus_rev18_next_mean": float((winners_df.winner_reward_next - winners_df.rev18_next).mean()),
        },
        "paired_power_diagnostics": power,
    }


def read_validation_root(root_file: Path) -> bytes:
    raw_root = root_file.read_bytes()
    if len(raw_root) == 64:
        try:
            root = bytes.fromhex(raw_root.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            root = raw_root
    else:
        root = raw_root
    if len(root) != 32:
        raise ValueError("validation root must be exactly 32 bytes, or 64 hex characters encoding them")
    return root


def score_validity(out: pd.DataFrame, pol: pd.DataFrame, root_file: Path) -> dict:
    root = read_validation_root(root_file)
    val_assets = sorted(pol.asset.unique())
    months = sorted(pol.month.unique())

    def one(kind: str, residual: bool) -> dict:
        records = []
        for month in months:
            memory = out[(out.month < month) & (out.asset.isin(DEVELOPMENT_ASSETS) | (out.month >= "2024-01"))]
            current = out[(out.month == month) & out.asset.isin(val_assets)]
            ctx = current.drop_duplicates("asset").copy()
            if kind == "placebo":
                seed = int.from_bytes(sha256(root + b"placebo" + month.encode()).digest()[:8], "big")
                scores = context_scores(memory, ctx, placebo=True, placebo_seed=seed, use_asset_residual=residual)
            else:
                scores = context_scores(memory, ctx, use_asset_residual=residual)
            for action in ACTIONS:
                tmp = ctx[["asset", "month"]].copy()
                tmp["action"] = action
                tmp["score"] = scores[action]
                records.append(tmp)
        sco = pd.concat(records, ignore_index=True)
        rew = out[out.asset.isin(val_assets) & out.month.isin(months)][["asset", "month", "action", "reward"]]
        z = sco.merge(rew, on=["asset", "month", "action"])
        z["reward_ad"] = z.reward - z.groupby("action").reward.transform("mean")
        z["score_ad"] = z.score - z.groupby("action").score.transform("mean")
        return {
            "overall_action_demeaned_corr": float(np.corrcoef(z.score_ad, z.reward_ad)[0, 1]),
            "per_action": {
                a: float(np.corrcoef(g.score, g.reward)[0, 1])
                for a, g in z.groupby("action") if g.score.std() and g.reward.std()
            },
        }

    return {
        f"{kind}_residual_{residual}": one(kind, residual)
        for kind in ("transfer", "placebo") for residual in (False, True)
    }


def split_half(out: pd.DataFrame, pol: pd.DataFrame, data_dir: Path) -> dict:
    val_assets = sorted(pol.asset.unique())
    symbols = list(DEVELOPMENT_ASSETS) + val_assets
    panel = load_panel(data_dir, symbols)
    feats = compute_feature_matrices(panel)
    positions = month_positions(panel.dates, VALIDATION_MONTHS)
    rows = []
    for sym in val_assets:
        ai = panel.asset_index[sym]
        for month, (st, en) in positions.items():
            stop = en - 1
            idx = np.arange(st, stop)
            even, odd = np.arange(0, len(idx), 2), np.arange(1, len(idx), 2)
            for action in ACTIONS:
                pred = pipeline_predictions(action, feats, ai, st, stop)
                target = feats["target"][st:stop, ai]
                rows.append({
                    "asset": sym,
                    "month": month,
                    "action": action,
                    "ic_even": spearman_ic(pred[even], target[even]),
                    "ic_odd": spearman_ic(pred[odd], target[odd]),
                })
    df = pd.DataFrame(rows)
    by_action = {}
    for action, g in df.groupby("action"):
        ok = np.isfinite(g.ic_even) & np.isfinite(g.ic_odd)
        x, y = g.ic_even[ok].to_numpy(), g.ic_odd[ok].to_numpy()
        r = float(np.corrcoef(x, y)[0, 1])
        by_action[action] = {
            "split_half_corr": r,
            "spearman_brown_reliability": float(2 * r / (1 + r)) if r != -1 else float("nan"),
            "mean_abs_split_diff": float(np.mean(np.abs(x - y))),
            "n": int(ok.sum()),
        }
    pooled = df[np.isfinite(df.ic_even) & np.isfinite(df.ic_odd)]
    r = float(np.corrcoef(pooled.ic_even, pooled.ic_odd)[0, 1])
    return {"by_action": by_action, "pooled": {"split_half_corr": r, "spearman_brown_reliability": 2 * r / (1 + r), "n": len(pooled)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=Path, default=Path("artifacts/fmrb1_validation"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/fmrb1_crypto"))
    ap.add_argument("--root-file", type=Path, default=None)
    ap.add_argument("--split-half", action="store_true")
    args = ap.parse_args()
    out = pd.read_csv(args.artifact_dir / "outcome_matrix.csv")
    pol = pd.read_csv(args.artifact_dir / "policy_rows.csv")
    out["month"] = out.month.astype(str)
    pol["month"] = pol.month.astype(str)
    result = persistence_and_power(out, pol)
    if args.root_file is not None:
        result["score_validity"] = score_validity(out, pol, args.root_file)
    if args.split_half:
        result["split_half"] = split_half(out, pol, args.data_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
