"""Validate Binance equity-perp instantaneous impact premium from causal depth streams."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_IMN_USD = 4_000.0


def iter_jsonl(paths: list[Path]):
    for path in paths:
        resolved = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.jsonl.gz")) if path.is_dir() else [path]
        for file_path in resolved:
            handle_cm = gzip.open(file_path, "rt", encoding="utf-8") if str(file_path).endswith(".gz") else open(file_path, encoding="utf-8")
            with handle_cm as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        # The live recorder can be midway through appending the
                        # final line while a causal freeze reads the hour file.
                        continue


def load_depth_rows(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    rows = []
    for row in iter_jsonl(paths):
        if row.get("event") != "depthUpdate":
            continue
        base = str(row.get("symbol", "")).removesuffix("USDT").upper()
        if base not in symbols:
            continue
        data = row.get("data") or {}
        try:
            bids = [[float(price), float(qty)] for price, qty in data.get("b", [])]
            asks = [[float(price), float(qty)] for price, qty in data.get("a", [])]
            event_ms = int(data.get("E") or 0)
        except (TypeError, ValueError):
            continue
        if bids and asks and event_ms:
            try:
                receipt_ms = int(float(row.get("recv_unix")) * 1000.0)
            except (TypeError, ValueError):
                receipt_ms = event_ms
            rows.append({"symbol": base, "recv_ms": receipt_ms, "exchange_ms": event_ms, "bids": bids, "asks": asks})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["symbol", "recv_ms"])


def load_mark_rows(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    rows = []
    for row in iter_jsonl(paths):
        if row.get("event") != "markPriceUpdate":
            continue
        base = str(row.get("symbol", "")).removesuffix("USDT").upper()
        if base not in symbols:
            continue
        data = row.get("data") or {}
        try:
            exchange_ms = int(data.get("E") or 0)
            try:
                receipt_ms = int(float(row.get("recv_unix")) * 1000.0)
            except (TypeError, ValueError):
                receipt_ms = exchange_ms
            rows.append({
                "symbol": base,
                "recv_ms": receipt_ms,
                "exchange_ms": exchange_ms,
                "mark": float(data.get("p") or 0.0),
                "index": float(data.get("i") or 0.0),
                "funding_rate": float(data.get("r") or 0.0),
                "next_funding_ms": int(data.get("T") or 0),
            })
        except (TypeError, ValueError):
            continue
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["symbol", "recv_ms"])


def impact_price(levels: list[list[float]], side: str, imn_usd: float) -> tuple[float | None, float]:
    """Average fill price and covered fraction for executing a fixed notional."""
    if imn_usd <= 0.0:
        return None, 0.0
    parsed = []
    for level in levels:
        try:
            price, qty = float(level[0]), float(level[1])
        except (TypeError, ValueError, IndexError):
            continue
        if price > 0.0 and qty > 0.0:
            parsed.append([price, qty])
    ordered = sorted(parsed, key=lambda level: level[0], reverse=(side == "bid"))
    remaining = float(imn_usd)
    shares = 0.0
    notional = 0.0
    for price, qty in ordered:
        available = price * qty
        take_notional = min(remaining, available)
        take_qty = take_notional / price
        shares += take_qty
        notional += take_notional
        remaining -= take_notional
        if remaining <= 1e-9:
            break
    if shares <= 0.0:
        return None, 0.0
    return notional / shares, 1.0 - max(0.0, remaining) / imn_usd


def instantaneous_premium(impact_bid: float | None, impact_ask: float | None, index: float) -> float | None:
    if impact_bid is None or impact_ask is None or index <= 0.0:
        return None
    return (max(0.0, impact_bid - index) - max(0.0, index - impact_ask)) / index


def funding_after_deadband(premium: pd.Series, coefficient: float = 1.0, deadband: float = 0.0005) -> pd.Series:
    adjusted = premium * coefficient
    excess = adjusted.abs() - deadband
    return np.where(excess > 0.0, np.sign(adjusted) * excess, 0.0)


def pearson_or_none(left: pd.Series, right: pd.Series) -> float | None:
    pair = pd.concat([left, right], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 20 or pair.iloc[:, 0].std() == 0.0 or pair.iloc[:, 1].std() == 0.0:
        return None
    value = pair.iloc[:, 0].corr(pair.iloc[:, 1])
    return float(value) if np.isfinite(value) else None


def summarize_frame(frame: pd.DataFrame, symbol: str) -> dict:
    valid = frame.dropna(subset=["premium_index"])
    funding = frame["funding_rate"].dropna()
    premium_bps = valid["premium_index"] * 10_000.0
    funding_bps = valid["funding_rate"] * 10_000.0
    error_bps = (valid["premium_index"] - valid["funding_rate"]).abs() * 10_000.0
    deadband_error_bps = (valid["instantaneous_funding_after_deadband"] - valid["funding_rate"]).abs() * 10_000.0
    offhours_error_bps = (valid["instantaneous_funding_offhours"] - valid["funding_rate"]).abs() * 10_000.0
    return {
        "symbol": symbol,
        "depth_rows": int(len(frame)),
        "valid_rows": int(len(valid)),
        "start_utc": str(pd.to_datetime(int(frame["recv_ms"].min()), unit="ms", utc=True)),
        "end_utc": str(pd.to_datetime(int(frame["recv_ms"].max()), unit="ms", utc=True)),
        "mean_impact_bid_coverage": float(frame["impact_bid_coverage"].mean()),
        "mean_impact_ask_coverage": float(frame["impact_ask_coverage"].mean()),
        "full_visible_imn_fraction": float(((frame["impact_bid_coverage"] >= 0.999999) & (frame["impact_ask_coverage"] >= 0.999999)).mean()),
        "mean_instantaneous_premium_bps": float(premium_bps.mean()) if len(premium_bps) else None,
        "median_instantaneous_premium_bps": float(premium_bps.median()) if len(premium_bps) else None,
        "p90_instantaneous_premium_bps": float(premium_bps.quantile(0.9)) if len(premium_bps) else None,
        "nonzero_instantaneous_premium_fraction": float((premium_bps != 0.0).mean()) if len(premium_bps) else None,
        "premium_above_positive_deadband_fraction": float((valid["premium_index"] > 0.0005).mean()) if len(valid) else None,
        "mean_instantaneous_funding_after_deadband_bps": float(valid["instantaneous_funding_after_deadband"].mean() * 10_000.0) if len(valid) else None,
        "median_instantaneous_funding_after_deadband_bps": float(valid["instantaneous_funding_after_deadband"].median() * 10_000.0) if len(valid) else None,
        "latest_funding_bps_per_event": float(funding.iloc[-1] * 10_000.0) if len(funding) else None,
        "contemporaneous_premium_funding_corr": pearson_or_none(valid["premium_index"], valid["funding_rate"]),
        "contemporaneous_premium_funding_mae_bps": float(error_bps.mean()) if len(error_bps) else None,
        "contemporaneous_deadband_funding_corr": pearson_or_none(valid["instantaneous_funding_after_deadband"], valid["funding_rate"]),
        "contemporaneous_deadband_funding_mae_bps": float(deadband_error_bps.mean()) if len(deadband_error_bps) else None,
        "contemporaneous_offhours_deadband_funding_mae_bps": float(offhours_error_bps.mean()) if len(offhours_error_bps) else None,
        "latest_impact_spread_bps": float((frame["impact_ask"].iloc[-1] / frame["impact_bid"].iloc[-1] - 1.0) * 10_000.0) if len(frame) else None,
    }


def build_impact_premium_observations(
    depth: pd.DataFrame,
    marks: pd.DataFrame,
    symbols: list[str] | set[str],
    imn_usd: float | dict[str, float] = DEFAULT_IMN_USD,
    tolerance_ms: int = 1_500,
) -> dict[str, pd.DataFrame]:
    """Align depth rows to the latest already-received mark and compute impact premia."""
    symbol_set = {symbol.upper().removesuffix("USDT") for symbol in symbols}
    observations = {}
    for symbol in sorted(symbol_set):
        dep = depth.loc[depth["symbol"] == symbol].copy()
        mar = marks.loc[marks["symbol"] == symbol, ["recv_ms", "mark", "index", "funding_rate", "next_funding_ms"]].copy()
        if dep.empty or mar.empty:
            continue
        merged = pd.merge_asof(
            dep.sort_values("recv_ms"),
            mar.sort_values("recv_ms"),
            on="recv_ms",
            direction="backward",
            tolerance=int(tolerance_ms),
        ).dropna(subset=["index"])
        if merged.empty:
            continue
        if isinstance(imn_usd, dict):
            symbol_imn = float(imn_usd.get(symbol, imn_usd.get(symbol + "USDT", DEFAULT_IMN_USD)))
        else:
            symbol_imn = float(imn_usd)
        bid_values = merged["bids"].map(lambda levels, imn=symbol_imn: impact_price(levels, "bid", imn))
        ask_values = merged["asks"].map(lambda levels, imn=symbol_imn: impact_price(levels, "ask", imn))
        merged["imn_usd"] = symbol_imn
        merged["impact_bid"] = [value[0] for value in bid_values]
        merged["impact_bid_coverage"] = [value[1] for value in bid_values]
        merged["impact_ask"] = [value[0] for value in ask_values]
        merged["impact_ask_coverage"] = [value[1] for value in ask_values]
        merged["premium_index"] = [
            instantaneous_premium(bid, ask, index)
            for bid, ask, index in zip(merged["impact_bid"], merged["impact_ask"], merged["index"])
        ]
        merged["instantaneous_funding_after_deadband"] = funding_after_deadband(merged["premium_index"])
        merged["instantaneous_funding_offhours"] = funding_after_deadband(merged["premium_index"], coefficient=0.5)
        observations[symbol] = merged
    return observations


def analyze_impact_premium(depth_paths: list[Path], mark_paths: list[Path], symbols: list[str], imn_usd: float = DEFAULT_IMN_USD, tolerance_ms: int = 1_500) -> dict:
    symbol_set = {symbol.upper().removesuffix("USDT") for symbol in symbols}
    depth = load_depth_rows(depth_paths, symbol_set)
    marks = load_mark_rows(mark_paths, symbol_set)
    if depth.empty or marks.empty:
        return {"research_only": True, "symbols": {}, "error": "missing depth or mark stream rows"}
    observations = build_impact_premium_observations(depth, marks, symbol_set, imn_usd=imn_usd, tolerance_ms=tolerance_ms)
    outputs = {symbol: summarize_frame(frame, symbol) for symbol, frame in observations.items()}
    return {
        "research_only": True,
        "imn_usd": float(imn_usd),
        "alignment_tolerance_ms": int(tolerance_ms),
        "coverage_note": "depth20 can be shallower than the official IMN; partial impact prices are extrapolation-free truncations and coverage is reported separately",
        "causality_note": "rows are aligned by local receipt time, not exchange event time, so a later-arriving mark cannot leak into an earlier depth snapshot; realized settlement validation still requires the post-boundary funding row or delayed archive",
        "symbols": outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--mark-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--symbols", default="NVDA,MU,AMD,TSLA,CRCL,SNDK,GOOGL,INTC,MRVL,EWY")
    parser.add_argument("--imn-usd", type=float, default=DEFAULT_IMN_USD)
    parser.add_argument("--tolerance-ms", type=int, default=1_500)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze_impact_premium(
        args.depth_paths,
        args.mark_paths,
        [value.strip() for value in args.symbols.split(",") if value.strip()],
        imn_usd=args.imn_usd,
        tolerance_ms=args.tolerance_ms,
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
