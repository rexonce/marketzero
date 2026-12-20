"""Replay frozen dividend-event shadows against forward spot/xyz captures."""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def open_jsonl(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_jsonl(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        if not path.exists():
            continue
        with open_jsonl(path) as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def expand_paths(values: list[str]) -> list[Path]:
    out = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            out.extend(sorted(path.glob("*.jsonl")) + sorted(path.glob("*.jsonl.gz")))
        else:
            out.append(path)
    return out


def path_hour_ms(path: Path) -> int | None:
    match = re.search(r"(20\d{6})_(\d{2})\.jsonl(?:\.gz)?$", path.name)
    if not match:
        return None
    return int(pd.Timestamp(f"{match.group(1)} {match.group(2)}:00:00", tz="UTC").timestamp() * 1000)


def relevant_files(paths: list[Path], targets_ms: list[int], slack_hours: int = 1) -> list[Path]:
    if not targets_ms:
        return paths
    selected = []
    minimum = min(targets_ms) - slack_hours * 3_600_000
    maximum = max(targets_ms) + slack_hours * 3_600_000
    for path in paths:
        hour = path_hour_ms(path)
        if hour is None or minimum <= hour <= maximum:
            selected.append(path)
    return selected


def extract_spot_quotes(paths: list[Path], symbol: str, targets_ms: list[int], tolerance_ms: int = 120_000) -> dict[int, dict]:
    """First causally executable spot quote at or after each target."""
    out = {}
    pending = sorted(set(int(x) for x in targets_ms))
    for path in relevant_files(paths, pending):
        if not path.exists():
            continue
        with open_jsonl(path) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") != "spot_book_ticker":
                    continue
                quote = (row.get("symbols") or {}).get(symbol)
                if not quote:
                    continue
                recv_ms = int(row.get("recv_ms") or 0)
                for target in pending:
                    if target in out or not (target <= recv_ms <= target + tolerance_ms):
                        continue
                    out[target] = {
                        "recv_ms": recv_ms,
                        "mid": float(quote["mid"]),
                        "bid": float(quote["bid"]),
                        "ask": float(quote["ask"]),
                        "bid_qty": float(quote.get("bid_qty") or 0.0),
                        "ask_qty": float(quote.get("ask_qty") or 0.0),
                        "spread_bps": float(quote.get("spread_bps") or 0.0),
                        "latency_ms": recv_ms - target,
                    }
    return out



def extract_synchronized_spot_quotes(
    paths: list[Path],
    symbol: str,
    target_hl_ms: dict[int, int],
    max_quote_age_ms: int = 5_000,
) -> dict[int, dict]:
    """Spot state synchronized to each causally captured Hyperliquid quote time.

    Hyperliquid metrics are minute snapshots while Binance spot quotes are roughly
    one-second polls.  Choosing first-after quotes independently can pair states
    minutes apart and manufacture basis movement.  The executable state is instead
    the latest spot quote causally available at the Hyperliquid snapshot time.
    """
    out = {}
    windows = {
        int(target): (int(hl_ms) - int(max_quote_age_ms), int(hl_ms))
        for target, hl_ms in target_hl_ms.items()
        if target is not None and hl_ms is not None
    }
    if not windows:
        return out
    hl_targets = list(windows.values())
    # Hourly files are keyed by their opening hour. A one-hour slack can still
    # miss the previous file when execution happens just after an hour rollover
    # but the freshest spot quote is a few seconds before that rollover.
    scan_targets = [end for _start, end in hl_targets]
    for path in relevant_files(paths, scan_targets, slack_hours=2):
        if not path.exists():
            continue
        with open_jsonl(path) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") != "spot_book_ticker":
                    continue
                quote = (row.get("symbols") or {}).get(symbol)
                if not quote:
                    continue
                try:
                    recv_ms = int(row.get("recv_ms") or 0)
                except (TypeError, ValueError):
                    continue
                for target, (start_ms, hl_ms) in windows.items():
                    if not (start_ms <= recv_ms <= hl_ms):
                        continue
                    if target in out and int(out[target]["recv_ms"]) >= recv_ms:
                        continue
                    out[target] = {
                        "recv_ms": recv_ms,
                        "mid": float(quote["mid"]),
                        "bid": float(quote["bid"]),
                        "ask": float(quote["ask"]),
                        "bid_qty": float(quote.get("bid_qty") or 0.0),
                        "ask_qty": float(quote.get("ask_qty") or 0.0),
                        "spread_bps": float(quote.get("spread_bps") or 0.0),
                        "latency_ms": int(hl_ms) - int(target),
                        "quote_age_ms": int(hl_ms) - recv_ms,
                        "synchronized_to_hl_ms": int(hl_ms),
                    }
    return out


def load_multiplier_series(paths: list[Path], symbol: str) -> list[dict]:
    rows = []
    for snap in read_jsonl(paths):
        item = (snap.get("symbols") or {}).get(symbol)
        if not item or item.get("ui_multiplier") is None:
            continue
        rows.append({
            "captured_ms": int(snap["captured_ms"]),
            "ui_multiplier": float(item["ui_multiplier"]),
            "pending_multiplier": item.get("pending_multiplier"),
            "pending_effective_at_utc": item.get("pending_effective_at_utc"),
        })
    return sorted(rows, key=lambda x: x["captured_ms"])


def load_hl_series(paths: list[Path], coin: str) -> list[dict]:
    rows = []
    for path in paths:
        for snap in read_jsonl([path]):
            try:
                ts = int(pd.Timestamp(snap["ts"]).timestamp() * 1000)
            except (KeyError, ValueError, TypeError):
                continue
            for asset in snap.get("assets") or []:
                if asset.get("coin") != coin:
                    continue
                if asset.get("mid_price") in (None, 0.0):
                    continue
                rows.append({
                    "ts_ms": ts,
                    "mid": float(asset["mid_price"]),
                    "mark": asset.get("mark_price"),
                    "oracle": asset.get("oracle_price"),
                    "funding_1h": asset.get("funding_1h"),
                    "premium": asset.get("premium"),
                    "open_interest": asset.get("open_interest"),
                    "day_notional_volume": asset.get("day_notional_volume"),
                })
    return sorted(rows, key=lambda x: x["ts_ms"])


def first_after(series: list[dict], target_ms: int, tolerance_ms: int) -> dict | None:
    for row in series:
        if target_ms <= int(row["ts_ms"]) <= target_ms + tolerance_ms:
            return {**row, "latency_ms": int(row["ts_ms"]) - target_ms}
    return None


def last_before(series: list[dict], target_ms: int, tolerance_ms: int) -> dict | None:
    best = None
    for row in series:
        ts = int(row["ts_ms"])
        if ts > target_ms:
            break
        if target_ms - ts <= tolerance_ms:
            best = row
    return best


def load_funding_rows(paths: list[Path], coin: str) -> list[dict]:
    rows = {}
    for row in read_jsonl(paths):
        if row.get("coin") == coin and row.get("funding_rate") is not None:
            rows[int(row["time_ms"])] = {"time_ms": int(row["time_ms"]), "funding_rate": float(row["funding_rate"])}
    return [rows[key] for key in sorted(rows)]


def load_liquidity_series(paths: list[Path], symbol: str) -> list[dict]:
    rows = []
    for snap in read_jsonl(paths):
        try:
            ts = int(pd.Timestamp(snap["ts"]).timestamp() * 1000)
        except (KeyError, TypeError, ValueError):
            continue
        for asset in snap.get("assets") or []:
            if asset.get("symbol") != symbol:
                continue
            rows.append({"ts_ms": ts, "impact_by_target": asset.get("impact_by_target") or {}})
    return sorted(rows, key=lambda x: x["ts_ms"])


def nearest_liquidity(series: list[dict], target_ms: int, tolerance_ms: int = 300_000) -> dict | None:
    """Latest liquidity snapshot causally available at the scheduled fill time."""
    best = None
    for row in series:
        ts = int(row["ts_ms"])
        if ts > target_ms:
            break
        if target_ms - ts <= tolerance_ms:
            best = row
    return best


def liquidity_cost(row: dict | None, notional: float, key: str) -> float | None:
    if not row:
        return None
    choices = row.get("impact_by_target") or {}
    if str(float(notional)) in choices:
        choice = choices[str(float(notional))]
    elif choices:
        nearest = min(choices, key=lambda x: abs(float(x) - float(notional)))
        choice = choices[nearest]
    else:
        return None
    if key == "two_leg_impact_bps":
        side_fields = ("spot_buy_complete", "perp_sell_complete")
    elif key == "exit_two_leg_impact_bps":
        side_fields = ("spot_sell_complete", "perp_buy_complete")
    else:
        side_fields = ()
    if side_fields and any(field in choice for field in side_fields):
        if any(choice.get(field) is False for field in side_fields):
            return None
    elif choice.get("spot_complete") is False or choice.get("perp_complete") is False:
        return None
    value = choice.get(key)
    return None if value is None else float(value)


def settlement_hour_ms(time_ms: int) -> int:
    return int(time_ms) // 3_600_000 * 3_600_000


def expected_settlement_hours(entry_exec_ms: int, exit_exec_ms: int) -> list[int]:
    first = (int(entry_exec_ms) // 3_600_000 + 1) * 3_600_000
    last = int(exit_exec_ms) // 3_600_000 * 3_600_000
    if first > last:
        return []
    return list(range(first, last + 1, 3_600_000))


def evaluate_event(
    freeze: dict,
    spot_quotes: dict[int, dict],
    hl_series: list[dict],
    funding_rows: list[dict],
    liquidity_series: list[dict],
    multiplier_series: list[dict] | None = None,
) -> dict:
    reference = int(pd.Timestamp(freeze["reference_time_utc"]).timestamp() * 1000)
    notional = float(freeze.get("notional_usd_per_leg") or 1000.0)
    multiplier_evidence = {"status": "not_requested"}
    if multiplier_series is not None:
        from scripts.replay_leveraged_distribution_shadow import event_multiplier_evidence

        multiplier_evidence = event_multiplier_evidence(multiplier_series, reference)
    multiplier_ratio = multiplier_evidence.get("multiplier_ratio")
    evaluations = []
    for entry_hours in freeze.get("entry_hours") or []:
        for exit_hours in freeze.get("exit_hours") or []:
            entry_ms = reference + int(float(entry_hours) * 3_600_000)
            exit_ms = reference + int(float(exit_hours) * 3_600_000)
            spot_entry = spot_quotes.get(entry_ms)
            spot_exit = spot_quotes.get(exit_ms)
            hl_entry = first_after(hl_series, entry_ms, 300_000)
            hl_exit = first_after(hl_series, exit_ms, 300_000)
            quotes_complete = bool(spot_entry and spot_exit and hl_entry and hl_exit)
            item = {
                "entry_hours": float(entry_hours),
                "exit_hours": float(exit_hours),
                "entry_target_utc": str(pd.to_datetime(entry_ms, unit="ms", utc=True)),
                "exit_target_utc": str(pd.to_datetime(exit_ms, unit="ms", utc=True)),
                "complete": False,
                "quotes_complete": quotes_complete,
            }
            if not quotes_complete:
                item["missing"] = {
                    "spot_entry": spot_entry is None,
                    "spot_exit": spot_exit is None,
                    "hl_entry": hl_entry is None,
                    "hl_exit": hl_exit is None,
                }
                evaluations.append(item)
                continue
            quantity = notional / float(spot_entry["mid"])
            spot_pnl = quantity * (float(spot_exit["mid"]) - float(spot_entry["mid"]))
            perp_pnl = quantity * (float(hl_exit["mid"]) - float(hl_entry["mid"]))
            price_pnl = spot_pnl - perp_pnl
            entry_exec_ms = max(int(spot_entry["recv_ms"]), int(hl_entry["ts_ms"]))
            exit_exec_ms = max(int(spot_exit["recv_ms"]), int(hl_exit["ts_ms"]))
            funding_cash = 0.0
            funding_events = []
            observed_hours = set()
            for funding in funding_rows:
                funding_ms = int(funding["time_ms"])
                if not (entry_exec_ms < funding_ms <= exit_exec_ms):
                    continue
                observed_hours.add(settlement_hour_ms(funding_ms))
                mark_row = last_before(hl_series, funding_ms, 300_000)
                mark = float(mark_row.get("mark") or mark_row.get("mid")) if mark_row else float(hl_entry["mid"])
                cash = float(funding["funding_rate"]) * quantity * mark
                funding_cash += cash
                funding_events.append({"time_ms": funding_ms, "rate_bps": float(funding["funding_rate"]) * 10_000.0, "cash": cash})
            expected_hours = expected_settlement_hours(entry_exec_ms, exit_exec_ms)
            missing_hours = [hour for hour in expected_hours if hour not in observed_hours]
            funding_complete = not missing_hours
            item["complete"] = funding_complete
            entry_liq = nearest_liquidity(liquidity_series, entry_ms)
            exit_liq = nearest_liquidity(liquidity_series, exit_ms)
            entry_cost = liquidity_cost(entry_liq, notional, "two_leg_impact_bps")
            exit_cost = liquidity_cost(exit_liq, notional, "exit_two_leg_impact_bps")
            visible_cost = (entry_cost or 0.0) + (exit_cost or 0.0) if entry_cost is not None and exit_cost is not None else None
            before_cost_bp = (price_pnl + funding_cash) / notional * 10_000.0
            dividend_bp = float(freeze["dividend_rate_usd"]) * quantity / notional * 10_000.0
            scenarios = {}
            for name, fraction in (freeze.get("dividend_capture_scenarios") or {}).items():
                gross = before_cost_bp + float(fraction) * dividend_bp
                scenarios[name] = {
                    "residual_before_cost_bps": gross,
                    "residual_after_visible_cost_bps": None if visible_cost is None else gross - visible_cost,
                }
            exact_multiplier_bp = None
            branch_multiplier_evidence = {"status": "not_requested"}
            branch_multiplier_ratio = None
            if multiplier_series is not None:
                from scripts.replay_leveraged_distribution_shadow import event_multiplier_evidence

                causal_series = [row for row in multiplier_series if int(row["captured_ms"]) <= exit_exec_ms]
                branch_multiplier_evidence = event_multiplier_evidence(causal_series, reference)
                if branch_multiplier_evidence.get("status") == "observed":
                    branch_multiplier_ratio = branch_multiplier_evidence.get("multiplier_ratio")
            if branch_multiplier_ratio is not None and float(branch_multiplier_ratio) > 1.0:
                exact_multiplier_bp = (float(branch_multiplier_ratio) - 1.0) * quantity * float(spot_exit["mid"]) / notional * 10_000.0
                gross = before_cost_bp + exact_multiplier_bp
                scenarios["exact_multiplier_mark"] = {
                    "residual_before_cost_bps": gross,
                    "residual_after_visible_cost_bps": None if visible_cost is None else gross - visible_cost,
                }
            item.update({
                "spot_entry": spot_entry,
                "spot_exit": spot_exit,
                "hl_entry": hl_entry,
                "hl_exit": hl_exit,
                "entry_basis_bps": (float(hl_entry["mid"]) / float(spot_entry["mid"]) - 1.0) * 10_000.0,
                "exit_basis_bps": (float(hl_exit["mid"]) / float(spot_exit["mid"]) - 1.0) * 10_000.0,
                "price_pnl_bps_before_dividend": price_pnl / notional * 10_000.0,
                "funding_pnl_bps_approx": funding_cash / notional * 10_000.0,
                "funding_events": funding_events,
                "entry_execution_ms": entry_exec_ms,
                "exit_execution_ms": exit_exec_ms,
                "expected_settlement_count": len(expected_hours),
                "missing_settlement_hours": [str(pd.to_datetime(hour, unit="ms", utc=True)) for hour in missing_hours],
                "funding_coverage_complete": funding_complete,
                "dividend_yield_at_entry_bps": dividend_bp,
                "exact_multiplier_credit_bps_at_exit_mark": exact_multiplier_bp,
                "multiplier_evidence_status": branch_multiplier_evidence.get("status"),
                "multiplier_ratio": branch_multiplier_ratio,
                "multiplier_increase_captured_utc": branch_multiplier_evidence.get("increase_captured_utc"),
                "event_window_multiplier_ratio": multiplier_ratio,
                "entry_visible_impact_bps": entry_cost,
                "exit_visible_impact_bps": exit_cost,
                "roundtrip_visible_impact_bps": visible_cost,
                "scenarios": scenarios,
                "cost_note": "visible impact excludes taker/maker fees, adverse selection, financing, transfer latency, liquidation losses, and dividend-crediting uncertainty",
            })
            evaluations.append(item)
    primary = next((x for x in evaluations if x["entry_hours"] == -24.0 and x["exit_hours"] == 24.0), None)
    return {
        "research_only": True,
        "live_trading_authorized": False,
        "event_key": freeze.get("event_key"),
        "symbol": freeze.get("symbol"),
        "reference_time_utc": freeze.get("reference_time_utc"),
        "primary_test": freeze.get("primary_test"),
        "primary_result": primary,
        "evaluations": evaluations,
        "multiplier_evidence": multiplier_evidence,
        "method_note": "long bStock/short Hyperliquid unit hedge; spot states are synchronized to Hyperliquid snapshot times rather than independently first-after; positive xyz funding accrues to the short perp leg; cash dividend scenarios are explicit fallbacks, while exact_multiplier_mark uses the on-chain ERC-8056 ratio marked at exit and does not yet model extra-unit hedge drift or rebalance liquidity",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-state", required=True)
    parser.add_argument("--spot-paths", nargs="+", required=True)
    parser.add_argument("--hl-metrics-paths", nargs="+", required=True)
    parser.add_argument("--funding-paths", nargs="+", required=True)
    parser.add_argument("--liquidity-paths", nargs="*", default=[])
    parser.add_argument("--multiplier-paths", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    freezes = read_jsonl([Path(args.freeze_state)])
    liquidity_paths = expand_paths(args.liquidity_paths)
    results = []
    for freeze in freezes:
        reference = int(pd.Timestamp(freeze["reference_time_utc"]).timestamp() * 1000)
        targets = []
        for entry_hours in freeze.get("entry_hours") or []:
            for exit_hours in freeze.get("exit_hours") or []:
                targets.extend([
                    reference + int(float(entry_hours) * 3_600_000),
                    reference + int(float(exit_hours) * 3_600_000),
                ])
        hl_series = load_hl_series(expand_paths(args.hl_metrics_paths), str(freeze["hl_coin"]))
        target_hl = {}
        for target in sorted(set(targets)):
            hl_quote = first_after(hl_series, target, 300_000)
            if hl_quote is not None:
                target_hl[int(target)] = int(hl_quote["ts_ms"])
        spot_quotes = extract_synchronized_spot_quotes(expand_paths(args.spot_paths), str(freeze["symbol"]), target_hl)
        funding_rows = load_funding_rows(expand_paths(args.funding_paths), str(freeze["hl_coin"]))
        liquidity_series = load_liquidity_series(liquidity_paths, str(freeze["symbol"]))
        multiplier_series = load_multiplier_series(expand_paths(args.multiplier_paths), str(freeze.get("symbol"))) if args.multiplier_paths else None
        results.append(evaluate_event(freeze, spot_quotes, hl_series, funding_rows, liquidity_series, multiplier_series))
    payload = {
        "research_only": True,
        "live_trading_authorized": False,
        "events": results,
        "caveat": "forward research replay only; incomplete rows are not evidence; visible costs exclude fees, adverse selection, financing, liquidation, transfer latency, and exact dividend-crediting mechanics",
    }
    out = Path(args.out)
    input_files = [Path(args.freeze_state)] + expand_paths(args.spot_paths) + expand_paths(args.hl_metrics_paths) + expand_paths(args.funding_paths) + expand_paths(args.liquidity_paths) + expand_paths(args.multiplier_paths)
    if out.resolve() in {path.resolve() for path in input_files}:
        raise ValueError("--out must not overwrite immutable input captures")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"events": len(results), "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
