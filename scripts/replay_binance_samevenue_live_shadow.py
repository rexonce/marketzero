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
    if "perp_mid" not in futures:
        return pd.DataFrame()
    perp = futures.loc[futures["perp_mid"].notna(), ["symbol", "second", "recv_ms", "perp_bid", "perp_ask", "perp_mid"]].copy()
    if perp.empty:
        return pd.DataFrame()
    perp = perp.sort_values("recv_ms").groupby(["symbol", "second"], as_index=False).last()
    spot_side = spot.rename(columns={"recv_ms": "spot_recv_ms"})
    perp = perp.rename(columns={"recv_ms": "perp_recv_ms"})
    merged = spot_side.merge(perp, on=["symbol", "second"], how="inner")
    if merged.empty:
        return merged
    merged["pair_recv_ms"] = merged[["spot_recv_ms", "perp_recv_ms"]].max(axis=1)
    return merged.dropna(subset=["spot_mid", "perp_mid"]).sort_values(["symbol", "second"]).reset_index(drop=True)


def funding_event_proxies(futures: pd.DataFrame, symbol: str, position_entry_ms: int, end_ms: int) -> list[dict]:
    """Extract settlement proxies directly from the mark stream.

    Funding evidence must not depend on whether the final pre-settlement mark
    happened to share an integer second with both quote streams. Local receipt
    time is used deliberately: a mark received only after the boundary was not
    causally available at settlement.
    """
    events = []
    if futures.empty or "mark" not in futures or "next_funding_ms" not in futures:
        return events
    frame = futures.loc[(futures["symbol"] == symbol) & futures["mark"].notna()].copy()
    if frame.empty:
        return events
    boundaries = sorted({
        int(value) for value in pd.to_numeric(frame["next_funding_ms"], errors="coerce").dropna()
        if int(value) > int(position_entry_ms) and int(value) <= int(end_ms)
    })
    for boundary_ms in boundaries:
        targeted = frame.loc[pd.to_numeric(frame["next_funding_ms"], errors="coerce") == boundary_ms]
        pre = targeted.loc[targeted["recv_ms"] < boundary_ms]
        if pre.empty:
            continue
        final = pre.sort_values("recv_ms").iloc[-1]
        events.append({
            "settlement_ms": int(boundary_ms),
            "settlement_utc": str(pd.to_datetime(boundary_ms, unit="ms", utc=True)),
            "rate": float(final["funding_rate"]),
            "rate_bps": float(final["funding_rate"]) * 10_000.0,
            "mark": float(final["mark"]),
            "proxy_age_seconds": (int(boundary_ms) - int(final["recv_ms"])) / 1000.0,
            "proxy_note": "final pre-boundary trailing markPrice stream funding rate by local receipt time; not yet an official archived settlement row",
        })
    return events


def value_live_shadow(merged: pd.DataFrame, futures: pd.DataFrame, weights: dict[str, float]) -> dict:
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
        for event in funding_event_proxies(futures, symbol, int(start["pair_recv_ms"]), int(end["pair_recv_ms"])):
            # Positive perpetual funding is paid by longs and received by shorts.
            funding_cash = float(event["rate"]) * quantity * float(event["mark"])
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


def decision_activation_second(decision: dict) -> int:
    candidates = []
    for key in ("decision_boundary", "created_utc"):
        if decision.get(key):
            ts = pd.Timestamp(decision[key])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            candidates.append(int(ts.timestamp()))
    if not candidates:
        return 0
    return max(candidates)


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
    activation_second = decision_activation_second(decision)
    if activation_second:
        merged = merged.loc[merged["second"] >= activation_second].copy()
    if merged.empty:
        raise ValueError("no synchronized live spot/perp rows for frozen weights after decision activation")
    valuation = value_live_shadow(merged, futures, weights)
    seconds = merged.groupby("symbol")["second"].agg(["min", "max"])
    return {
        "research_only": True,
        "live_trading_authorized": False,
        "decision_boundary": decision.get("decision_boundary"),
        "decision_created_utc": decision.get("created_utc"),
        "activation_utc": str(pd.to_datetime(activation_second, unit="s", utc=True)) if activation_second else None,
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
        input_paths = {
            args.decisions.resolve(),
            *(path.resolve() for path in expand_paths(args.futures_paths)),
            *(path.resolve() for path in expand_paths(args.spot_paths)),
        }
        if args.out.resolve() in input_paths:
            raise ValueError("--out must not overwrite immutable decisions or stream captures")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
