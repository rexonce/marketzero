"""Value frozen Binance same-venue carry decisions from synchronized live streams."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.analyze_binance_samevenue_microstructure import load_futures_rows, load_spot_rows


def finite_or_none(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return float(out) if np.isfinite(out) else None


def load_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def decision_weights(decision: dict) -> dict[str, float]:
    if isinstance(decision.get("weights"), dict):
        raw = decision["weights"]
    elif isinstance(decision.get("portfolios"), dict) and decision["portfolios"]:
        first = next(iter(decision["portfolios"].values()))
        raw = first.get("weights", {}) if isinstance(first, dict) else {}
    else:
        raw = {}
    return {str(key).upper(): float(value) for key, value in raw.items() if float(value) != 0.0}


def merge_live_streams(futures: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    if futures.empty or spot.empty:
        return pd.DataFrame()
    perp = futures.loc[futures["perp_mid"].notna(), ["symbol", "second", "perp_bid", "perp_ask", "perp_mid"]]
    perp = perp.sort_values("second").groupby(["symbol", "second"], as_index=False).last()
    mark_columns = ["symbol", "second", "mark", "index", "funding_rate", "next_funding_ms"]
    marks = futures.loc[futures["mark"].notna(), mark_columns]
    marks = marks.sort_values("second").groupby(["symbol", "second"], as_index=False).last()
    merged = spot.merge(perp, on=["symbol", "second"], how="inner").merge(marks, on=["symbol", "second"], how="left")
    if merged.empty:
        return merged
    merged[["mark", "index", "funding_rate", "next_funding_ms"]] = merged.groupby("symbol")[["mark", "index", "funding_rate", "next_funding_ms"]].ffill()
    return merged.dropna(subset=["spot_mid", "perp_mid"]).sort_values(["symbol", "second"]).reset_index(drop=True)


def funding_event_proxies(frame: pd.DataFrame) -> list[dict]:
    events = []
    if frame.empty or "next_funding_ms" not in frame:
        return events
    boundaries = sorted({
        int(value) for value in pd.to_numeric(frame["next_funding_ms"], errors="coerce").dropna()
        if int(value) >= int(frame["second"].min()) * 1000 and int(value) <= int(frame["second"].max()) * 1000
    })
    for boundary_ms in boundaries:
        boundary_second = boundary_ms // 1000
        targeted = frame.loc[pd.to_numeric(frame["next_funding_ms"], errors="coerce") == boundary_ms]
        pre = targeted.loc[targeted["second"] < boundary_second]
        if pre.empty:
            continue
        final = pre.iloc[-1]
        events.append({
            "settlement_ms": int(boundary_ms),
            "settlement_utc": str(pd.to_datetime(boundary_ms, unit="ms", utc=True)),
            "rate": float(final["funding_rate"]),
            "rate_bps": float(final["funding_rate"]) * 10_000.0,
            "proxy_age_seconds": int(boundary_second - int(final["second"])),
            "proxy_note": "final pre-boundary trailing markPrice stream funding rate; not yet an official archived settlement row",
        })
    return events


def value_live_shadow(merged: pd.DataFrame, weights: dict[str, float]) -> dict:
    symbols = {}
    portfolio_price = 0.0
    portfolio_funding = 0.0
    missing = []
    for symbol, weight in sorted(weights.items()):
        frame = merged.loc[merged["symbol"] == symbol].sort_values("second")
        if len(frame) < 2:
            missing.append(symbol)
            continue
        start = frame.iloc[0]
        end = frame.iloc[-1]
        quantity = float(weight) / float(start["spot_mid"])
        price_pnl = quantity * (float(end["spot_mid"]) - float(start["spot_mid"])) - quantity * (float(end["perp_mid"]) - float(start["perp_mid"]))
        funding_pnl = 0.0
        events = []
        for event in funding_event_proxies(frame):
            pre = frame.loc[frame["second"] < int(event["settlement_ms"] / 1000)].iloc[-1]
            # Positive perpetual funding is paid by longs and received by shorts.
            funding_cash = float(event["rate"]) * quantity * float(pre["mark"] if np.isfinite(pre.get("mark", np.nan)) else pre["perp_mid"])
            funding_pnl += funding_cash
            events.append({**event, "cash_fraction_of_portfolio": funding_cash})
        portfolio_price += price_pnl
        portfolio_funding += funding_pnl
        symbols[symbol] = {
            "weight": float(weight),
            "rows": int(len(frame)),
            "start_utc": str(pd.to_datetime(int(start["second"]), unit="s", utc=True)),
            "end_utc": str(pd.to_datetime(int(end["second"]), unit="s", utc=True)),
            "start_spot_mid": float(start["spot_mid"]),
            "end_spot_mid": float(end["spot_mid"]),
            "start_perp_mid": float(start["perp_mid"]),
            "end_perp_mid": float(end["perp_mid"]),
            "start_basis_bps": (float(start["perp_mid"]) / float(start["spot_mid"]) - 1.0) * 10_000.0,
            "end_basis_bps": (float(end["perp_mid"]) / float(end["spot_mid"]) - 1.0) * 10_000.0,
            "price_pnl_fraction_of_portfolio": price_pnl,
            "funding_pnl_fraction_of_portfolio": funding_pnl,
            "price_pnl_bps_of_portfolio": price_pnl * 10_000.0,
            "funding_pnl_bps_of_portfolio": funding_pnl * 10_000.0,
            "total_pnl_bps_of_portfolio": (price_pnl + funding_pnl) * 10_000.0,
            "funding_events": events,
        }
    total = portfolio_price + portfolio_funding
    return {
        "symbols": symbols,
        "missing_symbols": sorted(missing),
        "portfolio": {
            "price_pnl_fraction": portfolio_price,
            "funding_pnl_fraction": portfolio_funding,
            "total_pnl_fraction": total,
            "price_pnl_bps": portfolio_price * 10_000.0,
            "funding_pnl_bps": portfolio_funding * 10_000.0,
            "total_pnl_bps": total * 10_000.0,
        },
    }


def expand_paths(paths: list[Path]) -> list[Path]:
    out = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted(path.glob("*.jsonl")))
        elif path.exists():
            out.append(path)
    return out


def replay_live_shadow(
    decisions_path: Path,
    futures_paths: list[Path],
    spot_paths: list[Path],
    *,
    decision_boundary: str | None = None,
) -> dict:
    decisions = load_decisions(decisions_path)
    if decision_boundary is not None:
        decisions = [row for row in decisions if str(row.get("decision_boundary")) == decision_boundary]
    if not decisions:
        raise ValueError("no matching immutable forward decision")
    decision = decisions[-1]
    weights = decision_weights(decision)
    symbols = set(weights)
    futures = load_futures_rows(expand_paths(futures_paths), symbols)
    spot = load_spot_rows(expand_paths(spot_paths), symbols)
    merged = merge_live_streams(futures, spot)
    if merged.empty:
        raise ValueError("no synchronized live spot/perp rows for frozen weights")
    valuation = value_live_shadow(merged, weights)
    seconds = merged.groupby("symbol")["second"].agg(["min", "max"])
    return {
        "research_only": True,
        "live_trading_authorized": False,
        "decision_boundary": decision.get("decision_boundary"),
        "decision_created_utc": decision.get("created_utc"),
        "capture_start_utc": str(pd.to_datetime(int(seconds["min"].min()), unit="s", utc=True)),
        "capture_end_utc": str(pd.to_datetime(int(seconds["max"].max()), unit="s", utc=True)),
        "weights": weights,
        "method_note": "fixed-quantity long bStock/short perpetual valuation from synchronized live mids; positive funding accrues to the short perpetual leg; valuation starts at first synchronized capture, not necessarily the immutable activation boundary",
        "cost_note": "excludes entry/exit execution cost, maker adverse selection, financing, margin liquidation, corporate actions, transfer frictions, and missing pre-capture PnL",
        "settlement_note": "funding events use final pre-boundary stream proxies until official public settlement archives are available",
        **valuation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--futures-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--spot-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--decision-boundary", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = replay_live_shadow(
        args.decisions,
        args.futures_paths,
        args.spot_paths,
        decision_boundary=args.decision_boundary,
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        input_paths = {args.decisions.resolve(), *(path.resolve() for path in args.futures_paths), *(path.resolve() for path in args.spot_paths)}
        if args.out.resolve() in input_paths:
            raise ValueError("--out must not overwrite immutable decisions or stream captures")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
