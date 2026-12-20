"""Freeze a live-orderbook basis-z gated cross-venue carry decision."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.analyze_crossvenue_forward_snapshots import analyze_crossvenue_snapshots
from scripts.validate_crossvenue_funding_carry import discover_symbols, load_panel, trailing_metrics

CORE_SYMBOLS = ["NVDA", "GOOGL", "MU", "SNDK", "SPCX", "SKHY", "INTC", "TSLA", "MSTR", "MRVL", "CRCL", "AMD", "LITE"]


def as_naive_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def next_boundary(created: pd.Timestamp, hours: int = 4) -> pd.Timestamp:
    boundary = created.normalize()
    while boundary <= created:
        boundary += pd.Timedelta(hours=hours)
    return boundary


def load_candle_basis_series(symbol: str, artifact_root: Path) -> pd.Series:
    """Load synchronized candle basis without truncating recent closes for funding gaps."""
    lower = symbol.lower()
    okx_path = artifact_root / "okx_equity_commodity_candles" / f"{lower}usdt_4h.csv"
    hl_path = artifact_root / "hyperliquid_candles" / f"xyz_{lower}_1h.csv"
    if not okx_path.exists() or not hl_path.exists():
        return pd.Series(dtype=float)
    okx = pd.read_csv(okx_path, parse_dates=["date"]).set_index("date")
    hl = pd.read_csv(hl_path)
    hl["close_time"] = pd.to_datetime(hl["t"], unit="ms") + pd.Timedelta(hours=1)
    hl_close = hl.set_index("close_time")[["c"]].rename(columns={"c": "hl_close"})
    close_times = okx.index + pd.Timedelta(hours=4)
    frame = pd.DataFrame({"okx_close": okx["close"].to_numpy(), "hl_close": hl_close.reindex(close_times)["hl_close"].to_numpy()}, index=close_times).dropna()
    return ((frame["hl_close"] / frame["okx_close"] - 1.0) * 10_000.0).dropna()


def candle_basis_stats(frame: pd.Series, asof: pd.Timestamp) -> tuple[float, float]:
    basis = frame.dropna()
    if len(basis) < 60:
        return (np.nan, np.nan)
    required_end = asof.floor("4h")
    if basis.index.max() < required_end:
        return (np.nan, np.nan)
    regular_index = pd.date_range(basis.index.max() - pd.Timedelta(hours=4 * 83), basis.index.max(), freq="4h")
    window = basis.reindex(regular_index).dropna()
    if len(window) < 60:
        return (np.nan, np.nan)
    return float(window.mean()), float(window.std())


def build_diagnostics(panel: dict[str, pd.DataFrame], basis_series_by_symbol: dict[str, pd.Series], analysis: dict, asof: pd.Timestamp, trailing_days: int) -> list[dict]:
    live = {str(row.get("symbol", "")).replace("USDT", ""): row for row in analysis.get("symbols", [])}
    rows = []
    for symbol, frame in sorted(panel.items()):
        live_row = live.get(symbol)
        if live_row is None:
            continue
        history = frame.loc[(frame.index < asof) & (frame.index >= asof - pd.Timedelta(days=trailing_days))]
        metrics = trailing_metrics(history, trailing_days)
        funding_current = bool(len(frame.index)) and frame.index.max() >= asof.floor("4h")
        if not funding_current:
            metrics = None
        mean, std = candle_basis_stats(basis_series_by_symbol.get(symbol, pd.Series(dtype=float)).loc[lambda x: x.index < asof], asof)
        latest_basis = live_row.get("latest_basis_bps")
        live_mean = live_row.get("smooth3_basis_window_mean_bps")
        live_std = live_row.get("smooth3_basis_window_std_bps")
        gate_basis = live_row.get("smooth3_basis_bps") if live_row.get("smooth3_basis_bps") is not None else latest_basis
        z = np.nan if gate_basis is None or live_mean is None or live_std in (None, 0.0) else (float(gate_basis) - float(live_mean)) / float(live_std)
        rows.append({
            "symbol": symbol,
            "live_basis_bps": latest_basis,
            "candle_basis_mean_bps": mean if np.isfinite(mean) else None,
            "candle_basis_std_bps": std if np.isfinite(std) else None,
            "live_basis_z": float(z) if np.isfinite(z) else None,
            "gate_basis_bps": gate_basis,
            "live_basis_mean_bps": live_mean,
            "live_basis_std_bps": live_std,
            "candle_basis_z_diagnostic": None if latest_basis is None or not np.isfinite(std) or std == 0.0 else float((float(latest_basis) - mean) / std),
            "trailing_funding_annual": None if not metrics else metrics["annualized_funding"],
            "trailing_funding_positive_fraction": None if not metrics else metrics["positive_fraction"],
            "funding_history_current": funding_current,
            "latest_instant_spread_ann": live_row.get("latest_spread_ann"),
            "fresh_instant_spread": live_row.get("fresh_spread"),
            "visible_roundtrip_cost_bps": live_row.get("selected_roundtrip_cost_bps"),
            "taker_total_roundtrip_cost_bps": live_row.get("taker_total_roundtrip_cost_bps"),
            "passive_fee_floor_roundtrip_bps": live_row.get("passive_fee_floor_roundtrip_bps"),
            "taker_fee_roundtrip_bps": live_row.get("taker_fee_roundtrip_bps"),
            "fee_mode": live_row.get("fee_mode"),
            "visible_book_complete": live_row.get("visible_book_complete"),
            "history_end_utc": str(frame.index.max()),
            "latest_snapshot_utc": live_row.get("latest_snapshot_utc"),
            "snapshot_age_seconds": None if not live_row.get("latest_snapshot_utc") else max(0.0, (asof - pd.Timestamp(live_row["latest_snapshot_utc"])).total_seconds()),
        })
    return rows


def freeze_basis_z_decision(snapshot_path: Path, artifact_root: Path, decisions_path: Path, boundary: pd.Timestamp, created: pd.Timestamp, threshold: float, trailing_days: int, max_positions: int, max_cost_bps: float, funding_mode: str = "trailing", min_instant_net_carry_annual: float = 0.01) -> dict:
    if int(max_positions) > 4:
        raise ValueError("basis-z carry sizing supports at most four positions so every 0.25 weight matches the measured visible-book target")
    analysis = analyze_crossvenue_snapshots(snapshot_path, asof=created)
    symbols = [symbol for symbol in CORE_SYMBOLS if (artifact_root / "okx_equity_commodity_candles" / f"{symbol.lower()}usdt_4h.csv").exists()]
    if not symbols:
        symbols = discover_symbols(artifact_root)
    panel = load_panel(symbols, artifact_root)
    basis_series_by_symbol = {symbol: load_candle_basis_series(symbol, artifact_root) for symbol in panel}
    diagnostics = build_diagnostics(panel, basis_series_by_symbol, analysis, created, trailing_days)
    eligible = []
    for row in diagnostics:
        reasons = []
        if row["live_basis_z"] is None or row["live_basis_z"] < threshold:
            reasons.append("live basis z below gate")
        if row["snapshot_age_seconds"] is None or row["snapshot_age_seconds"] > 15 * 60:
            reasons.append("stale live order-book snapshot")
        if funding_mode in {"trailing", "both"}:
            if row["trailing_funding_annual"] is None or row["trailing_funding_annual"] <= 0.0:
                reasons.append("trailing funding not positive")
            if row["trailing_funding_positive_fraction"] is None or row["trailing_funding_positive_fraction"] < 0.7:
                reasons.append("trailing funding sign unstable")
        # The recorder defines instant spread as OKX minus Hyperliquid annualized
        # funding. For the frozen long-OKX/short-HL carry direction this must be
        # negative; otherwise the newest venue forecast already contradicts the trade.
        if funding_mode in {"instant", "both"} and (not row["fresh_instant_spread"] or row["latest_instant_spread_ann"] is None or row["latest_instant_spread_ann"] > -float(min_instant_net_carry_annual)):
            reasons.append("latest instant funding spread not supportive")
        if not row["visible_book_complete"]:
            reasons.append("incomplete visible book")
        if row["taker_total_roundtrip_cost_bps"] is None or row["taker_total_roundtrip_cost_bps"] > max_cost_bps:
            reasons.append("base-tier taker cost above gate")
        row["eligible"] = not reasons
        row["exclusion_reasons"] = reasons
        if not reasons:
            eligible.append(row)
    def rank_value(row: dict) -> float:
        if funding_mode == "instant":
            return -float(row["latest_instant_spread_ann"])
        value = row.get("trailing_funding_annual")
        return float(value) if value is not None else float("-inf")
    eligible.sort(key=rank_value, reverse=True)
    selected = eligible[:max_positions]
    weight = min(0.25, 1.0 / len(selected)) if selected else 0.0
    positions = {
        row["symbol"]: {
            "weight": weight,
            "direction": "long_okx_short_hl",
            "entry_reason": f"{funding_mode} cross-venue funding evidence with live order-book basis z above the ex ante risk gate and visible cost below threshold",
        }
        for row in selected
    }
    if analysis.get("target_notional_mismatch"):
        raise ValueError(f"visible-book cost snapshots use mixed target notionals: {analysis['target_notional_mismatch']}")
    measured_target_notional = float(analysis.get("target_notional") or 10_000.0)
    paper_equity = 4.0 * measured_target_notional
    record = {
        "decision_boundary": boundary.isoformat(),
        "created_utc": created.replace(tzinfo=timezone.utc).isoformat(),
        "experiment": f"okx_hyperliquid_basis_z_gated_{funding_mode}_carry_shadow",
        "research_only": True,
        "live_trading_authorized": False,
        "positions": positions,
        "cash_weight": 1.0 - weight * len(selected),
        "paper_equity_usd": paper_equity,
        "target_notional_per_position_usd": measured_target_notional,
        "cost_measurement_notional_usd": measured_target_notional,
        "sizing_note": "paper equity is four times the measured visible-book target, so each 0.25 position has the same notional used for visible-book cost measurement",
        "exit_policy": {
            "type": "instant_funding_spread_sign",
            "exit_spread_threshold_ann": 0.0,
            "confirmations": 2,
            "execution_delay_snapshots": 1,
        },
        "selection_meta": {
            "basis_z_threshold": threshold,
            "trailing_days": trailing_days,
            "max_positions": max_positions,
            "max_cost_bps": max_cost_bps,
            "funding_mode": funding_mode,
            "min_instant_net_carry_annual": min_instant_net_carry_annual,
            "diagnostics": diagnostics,
            "input_snapshot_rows": analysis.get("rows"),
            "selection_data_window": {"start_utc": analysis.get("start_utc"), "end_utc": analysis.get("end_utc")},
        },
        "causal_note": "selection uses candle/funding history and live order-book snapshots strictly before creation, which is strictly before the immutable execution boundary; unallocated weight is cash",
        "cost_note": "selection cost includes visible-book impact plus published base-tier OKX and trade[XYZ] taker open/close fees; it still excludes transfer latency, hidden liquidity, liquidation reserves, corporate-action adjustment risk, and market impact beyond the fixed target size",
    }
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    if decisions_path.exists():
        with decisions_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if existing.get("decision_boundary") == record["decision_boundary"]:
                    raise ValueError(f"decision boundary already frozen in {decisions_path}: {record['decision_boundary']}")
    with decisions_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshots", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/crossvenue_perp_metrics_5m.jsonl"))
    parser.add_argument("--artifact-root", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts"))
    parser.add_argument("--decisions", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/crossvenue_carry_forward/decisions_basis_z.jsonl"))
    parser.add_argument("--boundary")
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--trailing-days", type=int, default=14)
    parser.add_argument("--max-positions", type=int, default=3)
    parser.add_argument("--max-cost-bps", type=float, default=8.0)
    parser.add_argument("--funding-mode", choices=["trailing", "instant", "both"], default="trailing")
    parser.add_argument("--min-instant-net-carry-annual", type=float, default=0.01)
    args = parser.parse_args()
    created = as_naive_utc(pd.Timestamp.utcnow())
    boundary = as_naive_utc(args.boundary) if args.boundary else next_boundary(created)
    if boundary <= created:
        raise ValueError("decision boundary must be in the future")
    record = freeze_basis_z_decision(args.snapshots, args.artifact_root, args.decisions, boundary, created, args.threshold, args.trailing_days, args.max_positions, args.max_cost_bps, args.funding_mode, args.min_instant_net_carry_annual)
    print(json.dumps({"boundary": record["decision_boundary"], "positions": record["positions"], "cash_weight": record["cash_weight"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
