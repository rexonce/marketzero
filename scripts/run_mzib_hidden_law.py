"""Run the preregistered MZIB-0 hidden-law experiment benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.mzib import DEFAULT_BUDGET, run_benchmark

PREREG_PATH = Path(__file__).resolve().parent.parent / "docs" / "mzib0_preregistration.md"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_outputs(rows: list[dict], summary: dict, out_dir: Path, label: str) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"mzib0_hidden_law_{label}.jsonl"
    summary_path = out_dir / f"mzib0_hidden_law_{label}_summary.json"
    report_path = out_dir / f"mzib0_hidden_law_{label}_report.md"
    prereg_hash = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    metadata = {
        "event_type": "mzib0_hidden_law_benchmark",
        "research_only": True,
        "live_trading_authorized": False,
        "created_utc": utc_now(),
        "preregistration_path": str(PREREG_PATH),
        "preregistration_sha256": prereg_hash,
        "rows": len(rows),
    }
    for path in (raw_path, summary_path, report_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite frozen benchmark artifact: {path}")
    with raw_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"metadata": metadata}, sort_keys=True) + "\n")
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary_payload = {"metadata": metadata, "summary": summary}
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n")
    lines = [
        "# MZIB-0 hidden-law benchmark report",
        "",
        f"Created UTC: `{metadata['created_utc']}`",
        f"Preregistration SHA256: `{prereg_hash}`",
        "",
        "Research-only synthetic intelligence benchmark. This is not market alpha and not a trading result.",
        "",
        "## Agent summary",
        "",
        "| agent | non-null mean NRMSE | non-null mean prediction score | median queries to target | null false-claim rate | mean confidence null | mean confidence non-null |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for agent, stats in sorted(summary["agents"].items()):
        lines.append(
            f"| `{agent}` | {stats['non_null_mean_post_lock_normalized_rmse']:.4f} | "
            f"{stats['non_null_mean_post_lock_prediction_score']:.4f} | "
            f"{stats['non_null_median_queries_to_target']:.1f} | {stats['null_false_claim_rate']:.3f} | "
            f"{stats['mean_confidence_null']:.3f} | {stats['mean_confidence_non_null']:.3f} |"
        )
    lines.extend(["", "## Paired active comparisons", "", "| comparison | pairs | active win rate | mean active-baseline NRMSE |", "|---|---:|---:|---:|"])
    for name, stats in sorted(summary["paired"].items()):
        lines.append(f"| `{name}` | {stats['pairs']} | {stats['active_win_rate']:.3f} | {stats['mean_active_minus_baseline_nrmse']:.4f} |")
    lines.extend(["", "## Frozen acceptance criteria", ""])
    for key, value in sorted(summary["acceptance"].items()):
        lines.append(f"- `{key}`: **{value}**")
    lines.extend(["", "## Family summary", "", "| family | runs | mean NRMSE | false-claim rate |", "|---|---:|---:|---:|"])
    for family, stats in sorted(summary["families"].items()):
        lines.append(f"| `{family}` | {stats['runs']} | {stats['mean_post_lock_normalized_rmse']:.4f} | {stats['false_claim_rate']:.3f} |")
    report_path.write_text("\n".join(lines) + "\n")
    return raw_path, summary_path, report_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--validation-count", type=int, default=512)
    parser.add_argument("--out-dir", type=Path, default=Path("results/mzib"))
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    label = args.label or f"s{args.seed_start}_n{args.seeds}_b{args.budget}"
    rows, summary = run_benchmark(range(args.seed_start, args.seed_start + args.seeds), budget=args.budget, validation_count=args.validation_count)
    paths = write_outputs(rows, summary, args.out_dir, label)
    print(json.dumps({"rows": len(rows), "all_pass": summary["acceptance"]["all_pass"], "paths": [str(path) for path in paths]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
