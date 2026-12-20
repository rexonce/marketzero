"""Freeze causal funding forecasts reconstructed from impact-premium minute bars."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from functools import lru_cache

import pandas as pd
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_binance_premium_index import us_equity_offhours_mask
from scripts.impact_premium_tailer import DEFAULT_SYMBOLS
from scripts.leveraged_decay_perp_paper import iso_ms

FUNDING_INTERVAL_MINUTES = 480
TARGET_HORIZON_MINUTES = [300, 240, 180, 120, 60, 30, 15]
MODELS = ["zero_future", "last1", "mean15", "mean60", "interval_mean", "ewma_orderbook", "ewma_orderbook_piecewise", "ewma_momentum_piecewise", "displayed_persistence"]
CURRENT_MINUTE_EVENT_TYPE = "impact_premium_minute_v0_5"
HORIZON_MAX_LATENESS_MS = 90_000
EWMA_ALPHA_PER_SECOND = 0.001
DEFAULT_EWMA_ALPHA_PER_MINUTE = 1.0 - (1.0 - EWMA_ALPHA_PER_SECOND) ** 60


def minute_row_score(row: dict) -> tuple:
    version = 2 if row.get("event_type") == "impact_premium_minute_v0_5" else 1
    return (
        version,
        int(row.get("sample_count") or 0),
        bool(row.get("backfill_complete_minute")),
        int(row.get("written_ms") or 0),
    )


def row_available_at(row: dict, asof_ms: int | None) -> bool:
    return asof_ms is None or int(row.get("written_ms") or 0) <= int(asof_ms)


def choose_minute_rows(candidates: dict[str, dict[int, list[dict]]], asof_ms: int | None = None) -> dict[str, dict[int, dict]]:
    rows = defaultdict(dict)
    for symbol, by_minute in candidates.items():
        for minute_ms, versions in by_minute.items():
            available = [row for row in versions if row_available_at(row, asof_ms)]
            if not available:
                continue
            valid = [row for row in available if not row.get("reconstruction_invalidated")]
            invalidations = [row for row in available if row.get("reconstruction_invalidated")]
            if invalidations:
                latest_invalid = max(int(row.get("written_ms") or 0) for row in invalidations)
                latest_valid = max((int(row.get("written_ms") or 0) for row in valid), default=-1)
                if latest_invalid >= latest_valid:
                    continue
            if valid:
                rows[symbol][minute_ms] = max(valid, key=minute_row_score)
    return rows


def minute_rows(path: Path, asof_ms: int | None = None) -> dict[str, dict[int, dict]]:
    candidates = defaultdict(lambda: defaultdict(list))
    if not path.exists():
        return defaultdict(dict)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") != CURRENT_MINUTE_EVENT_TYPE:
                continue
            symbol = str(row.get("symbol"))
            minute_ms = int(row.get("minute_ms") or 0)
            candidates[symbol][minute_ms].append(row)
    return choose_minute_rows(candidates, asof_ms)


class MinuteArchive:
    """Incremental reader for the append-only minute archive."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.version = 0
        self.candidates = defaultdict(lambda: defaultdict(list))

    def refresh(self) -> None:
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        if size < self.offset:
            self.offset = 0
            self.candidates = defaultdict(lambda: defaultdict(list))
            self.version += 1
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
        end = chunk.rfind(b"\n")
        if end < 0:
            return
        usable = chunk[: end + 1]
        self.offset += len(usable)
        for raw in usable.splitlines():
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") != CURRENT_MINUTE_EVENT_TYPE:
                continue
            symbol = str(row.get("symbol"))
            minute_ms = int(row.get("minute_ms") or 0)
            self.candidates[symbol][minute_ms].append(row)
            self.version += 1

    def snapshot(self, asof_ms: int) -> dict[str, dict[int, dict]]:
        return choose_minute_rows(self.candidates, asof_ms)


def tail_lines(path: Path, tail_bytes: int = 3_000_000) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        start = max(0, size - tail_bytes)
        handle.seek(start)
        text = handle.read().decode("utf-8", errors="replace")
    if start:
        text = text.split("\n", 1)[-1]
    return text.splitlines()


def latest_mark_state(mark_dir: Path, symbols: set[str], now_ms: int, max_age_ms: int = 10_000) -> dict[str, dict]:
    moment = datetime.fromtimestamp(now_ms / 1000, timezone.utc)
    paths = [mark_dir / f"binance_execution_stream_{moment:%Y%m%d_%H}.jsonl"]
    state = {}
    for path in paths:
        for line in reversed(tail_lines(path)):
            if "markPriceUpdate" not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            symbol = row.get("symbol")
            if symbol not in symbols or symbol in state or row.get("event") != "markPriceUpdate":
                continue
            try:
                data = row.get("data") or {}
                recv_ms = int(float(row.get("recv_unix")) * 1000)
                if recv_ms > int(now_ms):
                    continue
                state[symbol] = {
                    "recv_ms": recv_ms,
                    "next_funding_ms": int(data["T"]),
                    "displayed_rate": float(data.get("r") or 0.0),
                    "index_price": float(data.get("i") or 0.0),
                    "stale": bool(now_ms - recv_ms > max_age_ms),
                }
            except (KeyError, TypeError, ValueError):
                continue
            if len(state) == len(symbols):
                break
    return state


def funding_rate_from_average(avg_premium: float) -> float:
    return avg_premium + max(-0.0005, min(0.0005, -avg_premium))

_POSITION_COEFFICIENT_CACHE = {}


def position_coefficients_for_interval(interval_start_ms: int) -> dict[int, float]:
    cached = _POSITION_COEFFICIENT_CACHE.get(int(interval_start_ms))
    if cached is not None:
        return cached
    minute_starts = [int(interval_start_ms) + pos * 60_000 for pos in range(FUNDING_INTERVAL_MINUTES)]
    midpoints = pd.to_datetime(pd.Series(minute_starts) + 30_000, unit="ms")
    index = pd.DatetimeIndex(midpoints)
    offhours = us_equity_offhours_mask(index)
    coefficients = {
        pos + 1: 0.5 if bool(offhours.iloc[pos]) else 1.0
        for pos in range(FUNDING_INTERVAL_MINUTES)
    }
    if len(_POSITION_COEFFICIENT_CACHE) > 32:
        _POSITION_COEFFICIENT_CACHE.clear()
    _POSITION_COEFFICIENT_CACHE[int(interval_start_ms)] = coefficients
    return coefficients


@lru_cache(maxsize=8192)
def minute_offhours_coefficient(minute_ms: int) -> float:
    midpoint = pd.to_datetime(int(minute_ms) + 30_000, unit="ms")
    index = pd.DatetimeIndex([midpoint])
    return 0.5 if bool(us_equity_offhours_mask(index).iloc[0]) else 1.0


def forecast_from_minutes(by_minute: dict[int, dict], interval_start_ms: int, boundary_ms: int, cutoff_ms: int, ewma_alpha: float | None = None, displayed_rate: float | None = None) -> dict:
    weights = list(range(1, FUNDING_INTERVAL_MINUTES + 1))
    total_weight = sum(weights)
    minute_start = interval_start_ms
    elapsed_positions = max(0, int((cutoff_ms - minute_start) // 60_000) + 1)
    elapsed_positions = min(elapsed_positions, FUNDING_INTERVAL_MINUTES)
    valid = {}
    for minute_ms, row in by_minute.items():
        position = int((minute_ms - minute_start) // 60_000) + 1
        if minute_ms < minute_start or minute_ms > cutoff_ms or position < 1 or position > FUNDING_INTERVAL_MINUTES:
            continue
        try:
            premium = float(row["premium"])
        except (KeyError, TypeError, ValueError):
            continue
        if premium == premium:
            valid[position] = row
    valid_positions = sorted(valid)
    premiums = [float(valid[pos]["premium"]) for pos in valid_positions]
    position_coefficients = position_coefficients_for_interval(interval_start_ms)
    known_weighted = sum(pos * float(valid[pos]["premium"]) * position_coefficients[pos] for pos in valid_positions)
    future_positions = set(range(elapsed_positions + 1, FUNDING_INTERVAL_MINUTES + 1))
    gap_positions = set(range(1, elapsed_positions + 1)) - set(valid_positions)
    unknown_positions = future_positions | gap_positions
    unknown_weight = sum(pos for pos in unknown_positions)
    unknown_coefficient_weight = sum(pos * position_coefficients[pos] for pos in unknown_positions)
    known_weight = total_weight - unknown_weight
    coverage_ratio = len(valid_positions) / elapsed_positions if elapsed_positions else 0.0
    sample_counts = [int(valid[pos].get("sample_count") or 0) for pos in valid_positions]
    mean_samples = sum(sample_counts) / len(sample_counts) if sample_counts else 0.0
    estimates = {}
    for model in MODELS:
        if model in {"ewma_orderbook", "ewma_orderbook_piecewise", "ewma_momentum_piecewise", "displayed_persistence"}:
            continue
        if model == "zero_future":
            future_value = 0.0
        elif model == "last1":
            future_value = premiums[-1] if premiums else 0.0
        elif model == "mean15":
            vals = premiums[-15:]
            future_value = sum(vals) / len(vals) if vals else 0.0
        elif model == "mean60":
            vals = premiums[-60:]
            future_value = sum(vals) / len(vals) if vals else 0.0
        elif model == "interval_mean":
            future_value = sum(premiums) / len(premiums) if premiums else 0.0
        else:
            raise ValueError(model)
        unknown_contribution = future_value * unknown_coefficient_weight if model != "zero_future" else 0.0
        avg = (known_weighted + unknown_contribution) / total_weight
        estimates[model] = {
            "future_value": future_value,
            "avg_premium": avg,
            "funding_rate": funding_rate_from_average(avg),
        }
    if displayed_rate is not None:
        displayed_avg = displayed_rate + (0.0005 if displayed_rate > 0.0 else -0.0005 if displayed_rate < 0.0 else 0.0)
        estimates["displayed_persistence"] = {
            "future_value": displayed_rate,
            "avg_premium": displayed_avg,
            "funding_rate": displayed_rate,
        }
    else:
        estimates["displayed_persistence"] = dict(estimates["zero_future"])
    if valid_positions:
        latest_position = valid_positions[-1]
        latest = valid[latest_position]
        try:
            impact_bid = float(latest["mean_impact_bid"])
            impact_ask = float(latest["mean_impact_ask"])
            index_price = float(latest["mean_index"])
            equilibrium = -(impact_ask - impact_bid) / (2.0 * index_price)
            alpha = min(0.40, max(0.02, float(ewma_alpha if ewma_alpha is not None else DEFAULT_EWMA_ALPHA_PER_MINUTE)))
            deviation = float(latest["premium"]) - equilibrium
            weighted_projection = 0.0
            boundary_projection = equilibrium
            for pos in sorted(future_positions):
                minutes_ahead = max(0, pos - latest_position)
                projected = equilibrium + deviation * ((1.0 - alpha) ** minutes_ahead)
                weighted_projection += pos * projected * position_coefficients[pos]
                boundary_projection = projected
            avg = (known_weighted + weighted_projection) / total_weight
            estimates["ewma_orderbook"] = {
                "future_value": boundary_projection,
                "avg_premium": avg,
                "funding_rate": funding_rate_from_average(avg),
                "ewma_alpha": alpha,
                "equilibrium_premium": equilibrium,
                "latest_deviation": deviation,
            }

            # Static-book EWMA mechanics are piecewise, not linear around a
            # negative half-spread "equilibrium": once the converging index
            # enters the impact bid/ask band, the official premium is exactly
            # zero. Keep the linear variant above only as a falsifiable baseline.
            impact_mid = (impact_bid + impact_ask) / 2.0
            decay = 1.0 - alpha
            weighted_piecewise = 0.0
            weighted_piecewise_future = 0.0
            boundary_piecewise = 0.0
            hit_minutes = math.inf
            if index_price < impact_bid:
                crossing_price = impact_bid
            elif index_price > impact_ask:
                crossing_price = impact_ask
            else:
                crossing_price = None
            if crossing_price is not None and 0.0 < decay < 1.0 and index_price != impact_mid:
                ratio = (crossing_price - impact_mid) / (index_price - impact_mid)
                if 0.0 < ratio < 1.0:
                    hit_minutes = math.log(ratio) / math.log(decay)
            for pos in sorted(future_positions):
                minutes_ahead = max(0, pos - latest_position)
                if crossing_price is None or minutes_ahead >= hit_minutes:
                    projected_piecewise = 0.0
                else:
                    projected_index = impact_mid + (index_price - impact_mid) * (decay ** minutes_ahead)
                    projected_piecewise = (
                        max(0.0, impact_bid - projected_index) - max(0.0, projected_index - impact_ask)
                    ) / projected_index
                contribution = pos * projected_piecewise * position_coefficients[pos]
                weighted_piecewise += contribution
                weighted_piecewise_future += contribution
                boundary_piecewise = projected_piecewise
            piecewise_avg = (known_weighted + weighted_piecewise_future) / total_weight
            estimates["ewma_orderbook_piecewise"] = {
                "future_value": boundary_piecewise,
                "avg_premium": piecewise_avg,
                "funding_rate": funding_rate_from_average(piecewise_avg),
                "ewma_alpha": alpha,
                "impact_mid_price": impact_mid,
                "projected_zero_crossing_minutes": None if math.isinf(hit_minutes) else hit_minutes,
                "static_book_assumption": True,
            }

            # Forward-test hypothesis: weekend impact-mid minute returns have
            # weak positive autocorrelation, so a static book under-persistent
            # after directional order-flow bursts. The momentum coefficient is
            # fixed ex ante rather than fitted per symbol at freeze time.
            momentum_decay = 0.12
            mid_returns = []
            previous = None
            for pos in valid_positions:
                row = valid[pos]
                try:
                    mid = (float(row["mean_impact_bid"]) + float(row["mean_impact_ask"])) / 2.0
                except (KeyError, TypeError, ValueError):
                    continue
                if previous is not None and pos == previous[0] + 1 and previous[1] > 0.0:
                    mid_returns.append(mid / previous[1] - 1.0)
                previous = (pos, mid)
            current_momentum = sum(mid_returns[-3:]) / len(mid_returns[-3:]) if mid_returns else 0.0
            max_ahead = max((max(0, pos - latest_position) for pos in future_positions), default=0)
            projected_mid = impact_mid
            projected_index = index_price
            projected_momentum = current_momentum
            spread_width = max(0.0, impact_ask - impact_bid)
            momentum_projections = {0: float(latest["premium"])}
            for step in range(1, max_ahead + 1):
                projected_mid *= max(0.5, 1.0 + projected_momentum)
                projected_index += alpha * (projected_mid - projected_index)
                step_bid = projected_mid - spread_width / 2.0
                step_ask = projected_mid + spread_width / 2.0
                momentum_projections[step] = (
                    max(0.0, step_bid - projected_index) - max(0.0, projected_index - step_ask)
                ) / projected_index
                projected_momentum *= momentum_decay
            weighted_momentum = 0.0
            boundary_momentum = momentum_projections.get(0, 0.0)
            for pos in sorted(future_positions):
                minutes_ahead = max(0, pos - latest_position)
                projected_momentum_premium = momentum_projections.get(minutes_ahead, boundary_momentum)
                weighted_momentum += pos * projected_momentum_premium * position_coefficients[pos]
                boundary_momentum = projected_momentum_premium
            momentum_avg = (known_weighted + weighted_momentum) / total_weight
            estimates["ewma_momentum_piecewise"] = {
                "future_value": boundary_momentum,
                "avg_premium": momentum_avg,
                "funding_rate": funding_rate_from_average(momentum_avg),
                "ewma_alpha": alpha,
                "impact_mid_price": impact_mid,
                "momentum_decay": momentum_decay,
                "current_momentum": current_momentum,
                "momentum_return_count": len(mid_returns),
                "moving_static_spread_assumption": True,
            }
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            estimates["ewma_orderbook"] = dict(estimates["last1"])
            estimates["ewma_orderbook_piecewise"] = dict(estimates["last1"])
            estimates["ewma_momentum_piecewise"] = dict(estimates["last1"])
    else:
        estimates["ewma_orderbook"] = dict(estimates["last1"])
        estimates["ewma_orderbook_piecewise"] = dict(estimates["last1"])
        estimates["ewma_momentum_piecewise"] = dict(estimates["last1"])
    return {
        "coverage_ratio": coverage_ratio,
        "mean_sample_count": mean_samples,
        "valid_positions": len(valid_positions),
        "elapsed_positions": elapsed_positions,
        "known_weight_fraction": known_weight / total_weight,
        "unknown_weight_fraction": unknown_weight / total_weight,
        "unknown_coefficient_weight_fraction": unknown_coefficient_weight / total_weight,
        "tradfi_offhours_adjusted": True,
        "estimates": estimates,
    }


_EWMA_ALPHA_CACHE = {}
EWMA_ESTIMATION_WINDOW_MS = 6 * 60 * 60 * 1000


def estimate_ewma_alpha(rows_by_symbol: dict[str, dict[int, dict]], cutoff_ms: int, cache_version: int | None = None) -> float:
    row_count = sum(len(by_minute) for by_minute in rows_by_symbol.values())
    latest_minute = max((max(by_minute) for by_minute in rows_by_symbol.values() if by_minute), default=0)
    use_cache = cache_version is not None
    cache_key = (int(cutoff_ms), row_count, int(latest_minute), int(cache_version or 0))
    cached = _EWMA_ALPHA_CACHE.get(cache_key) if use_cache else None
    if cached is not None:
        return cached
    gaps = []
    moves = []
    window_start = int(cutoff_ms) - EWMA_ESTIMATION_WINDOW_MS
    for by_minute in rows_by_symbol.values():
        minutes = sorted(ms for ms in by_minute if window_start <= int(ms) <= int(cutoff_ms))
        for first, second in zip(minutes, minutes[1:]):
            if second - first != 60_000 or minute_offhours_coefficient(first) != 0.5:
                continue
            row = by_minute[first]
            nxt = by_minute[second]
            try:
                impact_mid = (float(row["mean_impact_bid"]) + float(row["mean_impact_ask"])) / 2.0
                index_now = float(row["mean_index"])
                index_next = float(nxt["mean_index"])
            except (KeyError, TypeError, ValueError):
                continue
            gap = impact_mid - index_now
            if gap:
                gaps.append(gap)
                moves.append(index_next - index_now)
    if len(gaps) < 20:
        alpha = DEFAULT_EWMA_ALPHA_PER_MINUTE
    else:
        xx = sum(x * x for x in gaps)
        if xx <= 0:
            alpha = DEFAULT_EWMA_ALPHA_PER_MINUTE
        else:
            alpha = sum(x * y for x, y in zip(gaps, moves)) / xx
            alpha = min(0.40, max(0.02, alpha))
    if use_cache:
        if len(_EWMA_ALPHA_CACHE) > 32:
            _EWMA_ALPHA_CACHE.clear()
        _EWMA_ALPHA_CACHE[cache_key] = alpha
    return alpha


def horizon_window_open(now_ms: int, boundary_ms: int, horizon_minutes: int, max_lateness_ms: int = HORIZON_MAX_LATENESS_MS) -> bool:
    target_ms = int(boundary_ms) - int(horizon_minutes) * 60_000
    return target_ms <= int(now_ms) <= target_ms + int(max_lateness_ms)


def existing_keys(path: Path) -> set[tuple]:
    keys = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event_type") == "impact_premium_funding_forecast_v0_1":
                    keys.add((str(row.get("symbol")), int(row.get("boundary_ms") or 0), int(row.get("target_horizon_minutes") or 0), str(row.get("model")), str(row.get("status") or "frozen")))
    return keys


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def tail(symbols: set[str], minute_path: Path, mark_dir: Path, output: Path, poll_seconds: float, once: bool = False) -> None:
    written = existing_keys(output)
    minute_archive = MinuteArchive(minute_path)
    while True:
        now_ms = int(time.time() * 1000)
        minute_archive.refresh()
        rows = minute_archive.snapshot(now_ms)
        marks = latest_mark_state(mark_dir, symbols, now_ms)
        out = []
        alpha_cutoff_ms = ((now_ms - 10_000) // 60_000) * 60_000 - 60_000
        ewma_alpha = estimate_ewma_alpha(rows, alpha_cutoff_ms, cache_version=minute_archive.version)
        for symbol in sorted(symbols):
            mark = marks.get(symbol)
            if not mark or mark.get("stale"):
                continue
            boundary_ms = int(mark["next_funding_ms"])
            if now_ms >= boundary_ms:
                continue
            interval_start_ms = boundary_ms - FUNDING_INTERVAL_MINUTES * 60_000
            cutoff_ms = ((now_ms - 10_000) // 60_000) * 60_000 - 60_000
            if cutoff_ms < interval_start_ms:
                continue
            fc = forecast_from_minutes(rows.get(symbol, {}), interval_start_ms, boundary_ms, cutoff_ms, ewma_alpha=ewma_alpha, displayed_rate=mark["displayed_rate"])
            for horizon in TARGET_HORIZON_MINUTES:
                if not horizon_window_open(now_ms, boundary_ms, horizon):
                    continue
                if fc["coverage_ratio"] < 0.90 or fc["mean_sample_count"] < 30.0:
                    for model in MODELS:
                        key = (symbol, boundary_ms, horizon, model, "diagnostic_incomplete_interval")
                        if key in written:
                            continue
                        est = fc["estimates"][model]
                        out.append({
                            "event_type": "impact_premium_funding_forecast_v0_1",
                            "research_only": True,
                            "status": "diagnostic_incomplete_interval",
                            "executable_eligible": False,
                            "symbol": symbol,
                            "boundary_ms": boundary_ms,
                            "boundary_utc": iso_ms(boundary_ms),
                            "target_horizon_minutes": horizon,
                            "actual_horizon_minutes": (boundary_ms - now_ms) / 60_000,
                            "model": model,
                            "prediction": est["funding_rate"],
                            "prediction_bp": est["funding_rate"] * 10_000,
                            "predicted_avg_premium": est["avg_premium"],
                            "future_value": est["future_value"],
                            "coverage_ratio": fc["coverage_ratio"],
                            "mean_sample_count": fc["mean_sample_count"],
                            "valid_positions": fc["valid_positions"],
                            "elapsed_positions": fc["elapsed_positions"],
                            "known_weight_fraction": fc["known_weight_fraction"],
                            "unknown_weight_fraction": fc["unknown_weight_fraction"],
                            "data_cutoff_ms": cutoff_ms,
                            "data_cutoff_utc": iso_ms(cutoff_ms),
                            "displayed_rate_at_freeze": mark["displayed_rate"],
                            "index_price_at_freeze": mark["index_price"],
                            "ewma_alpha": est.get("ewma_alpha"),
                            "equilibrium_premium": est.get("equilibrium_premium"),
                            "frozen_ms": now_ms,
                            "frozen_utc": iso_ms(now_ms),
                        })
                        written.add(key)
                    continue
                for model in MODELS:
                    key = (symbol, boundary_ms, horizon, model, "frozen")
                    if key in written:
                        continue
                    est = fc["estimates"][model]
                    out.append({
                        "event_type": "impact_premium_funding_forecast_v0_1",
                        "research_only": True,
                        "status": "frozen",
                        "executable_eligible": True,
                        "symbol": symbol,
                        "boundary_ms": boundary_ms,
                        "boundary_utc": iso_ms(boundary_ms),
                        "target_horizon_minutes": horizon,
                        "actual_horizon_minutes": (boundary_ms - now_ms) / 60_000,
                        "model": model,
                        "prediction": est["funding_rate"],
                        "prediction_bp": est["funding_rate"] * 10_000,
                        "predicted_avg_premium": est["avg_premium"],
                        "future_value": est["future_value"],
                        "coverage_ratio": fc["coverage_ratio"],
                        "mean_sample_count": fc["mean_sample_count"],
                        "valid_positions": fc["valid_positions"],
                        "elapsed_positions": fc["elapsed_positions"],
                        "known_weight_fraction": fc["known_weight_fraction"],
                        "unknown_weight_fraction": fc["unknown_weight_fraction"],
                        "data_cutoff_ms": cutoff_ms,
                        "data_cutoff_utc": iso_ms(cutoff_ms),
                        "displayed_rate_at_freeze": mark["displayed_rate"],
                        "index_price_at_freeze": mark["index_price"],
                        "ewma_alpha": est.get("ewma_alpha"),
                        "equilibrium_premium": est.get("equilibrium_premium"),
                        "frozen_ms": now_ms,
                        "frozen_utc": iso_ms(now_ms),
                    })
                    written.add(key)
        append_rows(output, out)
        if once:
            return
        time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minute-path", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/impact_premium_minute.jsonl"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/impact_premium_funding_forecast_freeze.jsonl"))
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--symbols", nargs="*", default=sorted(DEFAULT_SYMBOLS))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    tail(set(args.symbols), args.minute_path, args.mark_dir, args.output, args.poll_seconds, args.once)
    return 0


if __name__ == "__main__":
    sys.exit(main())
