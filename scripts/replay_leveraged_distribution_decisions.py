"""Replay immutable leveraged-distribution policy decisions after their exits."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.replay_leveraged_distribution_shadow import (
    exact_event_reference_ms,
    evaluate_branch,
    iso_ms,
    load_exact_multiplier_events,
    load_multiplier_series,
    merged_multiplier_series,
    load_perp_marks,
    load_perp_quotes,
    load_spot_depths,
    load_spot_quotes,
    parse_ms,
    read_jsonl,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def shadow_by_event_key(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for row in rows:
        if row.get("freeze_type") == "leveraged_distribution_announcement_reaction_shadow" and row.get("event_key"):
            out[str(row["event_key"])] = row
    return out


def replayed_keys(path: Path) -> set[tuple[str, str]]:
    keys = set()
    for row in read_jsonl(path):
        if row.get("event_type") == "leveraged_distribution_policy_decision_replay":
            keys.add((str(row.get("event_key")), str(row.get("decision_target_utc") or row.get("decision_time_utc"))))
    return keys


def replay_policy_decisions(
    decision_rows: list[dict],
    shadow_rows: list[dict],
    calendar_rows: list[dict],
    futures_dir: Path,
    spot_dir: Path,
    multiplier_path: Path | None,
    exact_event_path: Path | None = None,
    now_ms: int | None = None,
) -> list[dict]:
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    shadows = shadow_by_event_key(shadow_rows)
    out = []
    for decision_row in decision_rows:
        if decision_row.get("freeze_type") != "leveraged_distribution_policy_decision":
            continue
        if decision_row.get("decision") != "enter":
            continue
        freeze = shadows.get(str(decision_row.get("event_key")))
        if freeze is None:
            out.append({
                "event_type": "leveraged_distribution_policy_decision_replay",
                "status": "missing_shadow_freeze",
                "event_key": decision_row.get("event_key"),
                "decision_target_utc": decision_row.get("decision_time_utc"),
                "evaluated_utc": utc_now(),
            })
            continue
        reference_ms = exact_event_reference_ms(freeze, calendar_rows)
        decision_ms = parse_ms(decision_row["decision_time_utc"])
        exit_ms = decision_ms + 24 * 3_600_000
        if now_ms < exit_ms + 600_000:
            continue
        symbol = str(freeze["symbol"]).upper()
        perp_symbol = str(freeze.get("perp_symbol") or f"{symbol}USDT")
        start_ms = decision_ms - 10_000
        end_ms = exit_ms + 600_000
        spots = load_spot_quotes(spot_dir, symbol, start_ms, end_ms)
        perps = load_perp_quotes(futures_dir, perp_symbol, start_ms, end_ms)
        marks = load_perp_marks(futures_dir, perp_symbol, start_ms, end_ms)
        multipliers = merged_multiplier_series(
            load_multiplier_series(multiplier_path, symbol, start_ms, end_ms),
            load_exact_multiplier_events(exact_event_path, symbol, start_ms, end_ms),
        )
        depths = load_spot_depths(spot_dir, symbol, start_ms, end_ms)
        branch = {"branch": "policy_fixed_24h_from_entry", "decision_ms": decision_ms}
        exit_hours = (exit_ms - reference_ms) / 3_600_000
        result = evaluate_branch(freeze, branch, exit_hours, spots, perps, marks, multipliers, depths, reference_ms)
        out.append({
            "event_type": "leveraged_distribution_policy_decision_replay",
            "research_only": True,
            "live_trading_authorized": False,
            "evaluated_utc": utc_now(),
            "policy_name": decision_row.get("policy_name"),
            "policy_expected_net_edge_bp": decision_row.get("expected_net_edge_bp"),
            "policy_edge_inputs": {
                "net70_distribution_bp": decision_row.get("net70_distribution_bp"),
                "visible_spread_cost_bp": decision_row.get("visible_spread_cost_bp"),
                "entry_basis_bp": decision_row.get("entry_basis_bp"),
                "basis_discount_cost_bp": decision_row.get("basis_discount_cost_bp"),
                "funding_cost_bp": decision_row.get("funding_cost_bp"),
                "amount_basis": decision_row.get("amount_basis"),
            },
            **result,
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision-path", type=Path, required=True)
    parser.add_argument("--shadow-freeze-path", type=Path, required=True)
    parser.add_argument("--calendar-paths", nargs="+", required=True)
    parser.add_argument("--futures-dir", type=Path, required=True)
    parser.add_argument("--spot-dir", type=Path, required=True)
    parser.add_argument("--multiplier-path", type=Path)
    parser.add_argument("--exact-event-path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asof-utc", default=None)
    args = parser.parse_args()
    now_ms = parse_ms(args.asof_utc) if args.asof_utc else int(time.time() * 1000)
    calendar_rows = []
    for path in args.calendar_paths:
        calendar_rows.extend(read_jsonl(Path(path)))
    rows = replay_policy_decisions(
        read_jsonl(args.decision_path),
        read_jsonl(args.shadow_freeze_path),
        calendar_rows,
        args.futures_dir,
        args.spot_dir,
        args.multiplier_path,
        args.exact_event_path,
        now_ms,
    )
    existing = replayed_keys(args.out)
    new_rows = [
        row for row in rows
        if (str(row.get("event_key")), str(row.get("decision_target_utc"))) not in existing
    ]
    if new_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"evaluated": len(rows), "new_rows": len(new_rows), "statuses": sorted({str(row.get("status")) for row in rows})}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
