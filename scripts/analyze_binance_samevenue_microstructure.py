"""Analyze aligned Binance bStock spot and equity-perpetual microstructure streams."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def finite_or_none(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return float(out) if np.isfinite(out) else None


def corr_or_none(left: pd.Series, right: pd.Series) -> float | None:
    pair = pd.concat([left, right], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 10 or pair.iloc[:, 0].std() == 0.0 or pair.iloc[:, 1].std() == 0.0:
        return None
    return finite_or_none(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def load_futures_rows(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                symbol = str(row.get("symbol") or "")
                if not symbol.endswith("USDT"):
                    continue
                base = symbol[:-4]
                if symbols and base not in symbols:
                    continue
                data = row.get("data") or {}
                event = row.get("event")
                recv_ms = int(float(row.get("recv_unix") or 0.0) * 1000.0)
                if event == "bookTicker":
                    try:
                        bid = float(data["b"]); ask = float(data["a"])
                        bid_qty = float(data.get("B") or 0.0); ask_qty = float(data.get("A") or 0.0)
                    except (KeyError, TypeError, ValueError):
                        continue
                    rows.append({
                        "symbol": base, "recv_ms": recv_ms, "perp_bid": bid, "perp_ask": ask,
                        "perp_mid": (bid + ask) / 2.0, "perp_bid_usd": bid * bid_qty, "perp_ask_usd": ask * ask_qty,
                        "perp_spread_bps": (ask / bid - 1.0) * 10_000.0,
                    })
                elif event == "markPriceUpdate":
                    try:
                        rows.append({
                            "symbol": base, "recv_ms": recv_ms,
                            "mark": float(data["p"]), "index": float(data["i"]),
                            "funding_rate": float(data.get("r") or 0.0),
                            "next_funding_ms": int(data.get("T") or 0),
                        })
                    except (KeyError, TypeError, ValueError):
                        continue
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["second"] = frame["recv_ms"] // 1000
    return frame.sort_values("recv_ms")


def load_spot_rows(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") != "spot_book_ticker":
                    continue
                recv_ms = int(row.get("recv_ms") or 0)
                for base, quote in (row.get("symbols") or {}).items():
                    if symbols and base not in symbols:
                        continue
                    try:
                        bid = float(quote["bid"]); ask = float(quote["ask"])
                        bid_qty = float(quote.get("bid_qty") or 0.0); ask_qty = float(quote.get("ask_qty") or 0.0)
                    except (KeyError, TypeError, ValueError):
                        continue
                    rows.append({
                        "symbol": base, "recv_ms": recv_ms, "spot_bid": bid, "spot_ask": ask,
                        "spot_mid": (bid + ask) / 2.0, "spot_bid_usd": bid * bid_qty, "spot_ask_usd": ask * ask_qty,
                        "spot_spread_bps": float(quote.get("spread_bps") or (ask / bid - 1.0) * 10_000.0),
                    })
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["second"] = frame["recv_ms"] // 1000
    return frame.sort_values("recv_ms").groupby(["symbol", "second"], as_index=False).last()


def load_futures_depth_rows(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") != "depthUpdate":
                    continue
                symbol = str(row.get("symbol") or "")
                base = symbol[:-4] if symbol.endswith("USDT") else symbol
                if symbols and base not in symbols:
                    continue
                data = row.get("data") or {}
                try:
                    bids = [[float(price), float(qty)] for price, qty in data.get("b", [])]
                    asks = [[float(price), float(qty)] for price, qty in data.get("a", [])]
                except (TypeError, ValueError):
                    continue
                if bids and asks:
                    rows.append({"symbol": base, "recv_ms": int(float(row.get("recv_unix") or 0.0) * 1000.0), "bids": bids, "asks": asks})
    return pd.DataFrame(rows).sort_values("recv_ms") if rows else pd.DataFrame()


def load_spot_depth_rows(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") != "spot_depth20":
                    continue
                base = str(row.get("symbol") or "").upper()
                if symbols and base not in symbols:
                    continue
                try:
                    bids = [[float(price), float(qty)] for price, qty in row.get("bids", [])]
                    asks = [[float(price), float(qty)] for price, qty in row.get("asks", [])]
                except (TypeError, ValueError):
                    continue
                if bids and asks:
                    rows.append({"symbol": base, "recv_ms": int(row.get("recv_ms") or 0), "bids": bids, "asks": asks})
    return pd.DataFrame(rows).sort_values("recv_ms") if rows else pd.DataFrame()


def impact_adverse_usd(levels: list[list[float]], side: str, quantity: float, reference_mid: float) -> tuple[float | None, float]:
    """Return adverse dollars versus best mid for a fixed unit quantity."""
    if quantity <= 0.0 or not levels or reference_mid <= 0.0:
        return None, 0.0
    ordered = sorted(
        (level for level in levels if level[1] > 0.0),
        key=lambda level: level[0],
        reverse=(side == "sell"),
    )
    remaining = float(quantity)
    covered = 0.0
    cost_notional = 0.0
    for price, qty in ordered:
        take = min(remaining, qty)
        covered += take
        cost_notional += take * price
        remaining -= take
        if remaining <= 1e-12:
            break
    if covered <= 0.0:
        return None, 0.0
    vwap = cost_notional / covered
    adverse = (vwap - reference_mid) * covered if side == "buy" else (reference_mid - vwap) * covered
    return max(0.0, adverse), covered


def book_mid(bids: list[list[float]], asks: list[list[float]]) -> float:
    return (bids[0][0] + asks[0][0]) / 2.0


def depth_execution_summary(futures_depth: pd.DataFrame, spot_depth: pd.DataFrame, notionals: list[float], max_depth_age_ms: int = 5_000) -> dict:
    if futures_depth.empty or spot_depth.empty:
        return {}
    out = {}
    for symbol, spot_group in spot_depth.groupby("symbol"):
        fut_group = futures_depth.loc[futures_depth["symbol"] == symbol].sort_values("recv_ms")
        if fut_group.empty:
            continue
        fut_times = fut_group["recv_ms"].to_numpy(dtype=np.int64)
        rows = []
        for _, spot_row in spot_group.sort_values("recv_ms").iterrows():
            pos = int(np.searchsorted(fut_times, int(spot_row["recv_ms"]), side="right") - 1)
            if pos < 0:
                continue
            fut_row = fut_group.iloc[pos]
            age_ms = int(spot_row["recv_ms"]) - int(fut_row["recv_ms"])
            if age_ms < 0 or age_ms > max_depth_age_ms:
                continue
            row = {"recv_ms": int(spot_row["recv_ms"]), "depth_age_ms": age_ms}
            for notional in notionals:
                spot_mid = book_mid(spot_row["bids"], spot_row["asks"])
                perp_mid = book_mid(fut_row["bids"], fut_row["asks"])
                quantity = notional / spot_mid if spot_mid > 0.0 else 0.0
                spot_buy, spot_buy_cov = impact_adverse_usd(spot_row["asks"], "buy", quantity, spot_mid)
                perp_sell, perp_sell_cov = impact_adverse_usd(fut_row["bids"], "sell", quantity, perp_mid)
                spot_sell, spot_sell_cov = impact_adverse_usd(spot_row["bids"], "sell", quantity, spot_mid)
                perp_buy, perp_buy_cov = impact_adverse_usd(fut_row["asks"], "buy", quantity, perp_mid)
                key = str(int(notional))
                values = [spot_buy, perp_sell, spot_sell, perp_buy]
                complete = all(coverage >= quantity - 1e-9 for coverage in [spot_buy_cov, perp_sell_cov, spot_sell_cov, perp_buy_cov])
                total_adverse = sum(values) if complete and all(value is not None for value in values) else np.nan
                row[f"visible_roundtrip_{key}_bps"] = total_adverse / notional * 10_000.0 if np.isfinite(total_adverse) and notional > 0.0 else np.nan
                row[f"visible_roundtrip_{key}_complete"] = complete
            rows.append(row)
        if rows:
            frame = pd.DataFrame(rows)
            summary = {"episodes": int(len(frame)), "median_depth_age_ms": finite_or_none(frame["depth_age_ms"].median())}
            for notional in notionals:
                key = str(int(notional))
                costs = frame[f"visible_roundtrip_{key}_bps"].dropna()
                complete = frame[f"visible_roundtrip_{key}_complete"]
                summary[f"median_visible_roundtrip_{key}_bps"] = finite_or_none(costs.median())
                summary[f"p90_visible_roundtrip_{key}_bps"] = finite_or_none(costs.quantile(0.9))
                summary[f"visible_roundtrip_{key}_complete_fraction"] = finite_or_none(complete.mean())
            out[symbol] = summary
    return out


def future_value_by_second(frame: pd.DataFrame, column: str, horizon_seconds: int) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    values = frame[column].to_numpy(dtype=float)
    seconds = frame["second"].to_numpy(dtype=int)
    positions = {int(sec): idx for idx, sec in enumerate(seconds)}
    for idx, sec in enumerate(seconds):
        future_idx = positions.get(int(sec + horizon_seconds))
        if future_idx is not None:
            out.iloc[idx] = values[future_idx]
    return out


def forward_returns(frame: pd.DataFrame, column: str, horizon_seconds: int) -> pd.Series:
    grouped = frame[column]
    current_second = frame["second"].to_numpy()
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    values = grouped.to_numpy(dtype=float)
    seconds = frame["second"].to_numpy(dtype=int)
    positions = {int(sec): idx for idx, sec in enumerate(seconds)}
    for idx, sec in enumerate(seconds):
        future_idx = positions.get(int(sec + horizon_seconds))
        if future_idx is not None and values[idx] > 0.0:
            out.iloc[idx] = (values[future_idx] / values[idx] - 1.0) * 10_000.0
    return out


def summarize_symbol(frame: pd.DataFrame, symbol: str, horizons: list[int]) -> dict:
    frame = frame.sort_values("second").reset_index(drop=True)
    out = {
        "symbol": symbol,
        "paired_seconds": int(len(frame)),
        "start_utc": str(pd.to_datetime(int(frame["second"].min()), unit="s", utc=True)),
        "end_utc": str(pd.to_datetime(int(frame["second"].max()), unit="s", utc=True)),
    }
    if len(frame) < 10:
        return out
    basis = (frame["perp_mid"] / frame["spot_mid"] - 1.0) * 10_000.0
    mark_index = (frame["mark"] / frame["index"] - 1.0) * 10_000.0
    funding_bps = frame["funding_rate"] * 10_000.0
    valid_funding = funding_bps.dropna()
    entry_halfspread = (frame["spot_ask"] - frame["spot_mid"] + frame["perp_mid"] - frame["perp_bid"]) / frame["spot_mid"] * 10_000.0
    executable_entry_basis = (frame["perp_bid"] / frame["spot_ask"] - 1.0) * 10_000.0
    out.update({
        "mean_perp_spot_basis_bps": finite_or_none(basis.mean()),
        "median_perp_spot_basis_bps": finite_or_none(basis.median()),
        "p10_perp_spot_basis_bps": finite_or_none(basis.quantile(0.1)),
        "p90_perp_spot_basis_bps": finite_or_none(basis.quantile(0.9)),
        "mean_mark_index_premium_bps": finite_or_none(mark_index.mean()),
        "median_mark_index_premium_bps": finite_or_none(mark_index.median()),
        "mean_funding_bps_per_event": finite_or_none(valid_funding.mean() if len(valid_funding) else np.nan),
        "latest_funding_bps_per_event": finite_or_none(valid_funding.iloc[-1] if len(valid_funding) else np.nan),
        "positive_funding_fraction": finite_or_none((valid_funding > 0.0).mean() if len(valid_funding) else np.nan),
        "median_spot_spread_bps": finite_or_none(frame["spot_spread_bps"].median()),
        "median_perp_spread_bps": finite_or_none(frame["perp_spread_bps"].median()),
        "median_topbook_entry_halfspread_bps": finite_or_none(entry_halfspread.median()),
        "estimated_topbook_roundtrip_cost_bps": finite_or_none(2.0 * entry_halfspread.median()),
        "median_executable_entry_basis_bps": finite_or_none(executable_entry_basis.median()),
        "p90_executable_entry_basis_bps": finite_or_none(executable_entry_basis.quantile(0.9)),
        "p99_executable_entry_basis_bps": finite_or_none(executable_entry_basis.quantile(0.99)),
        "p10_spot_ask_visible_usd": finite_or_none(frame["spot_ask_usd"].quantile(0.1)),
        "p10_spot_bid_visible_usd": finite_or_none(frame["spot_bid_usd"].quantile(0.1)),
        "p10_perp_ask_visible_usd": finite_or_none(frame["perp_ask_usd"].quantile(0.1)),
        "p10_perp_bid_visible_usd": finite_or_none(frame["perp_bid_usd"].quantile(0.1)),
    })
    for horizon in horizons:
        spot_fwd = forward_returns(frame, "spot_mid", horizon)
        perp_fwd = forward_returns(frame, "perp_mid", horizon)
        out[f"basis_corr_spot_fwd_{horizon}s"] = corr_or_none(basis, spot_fwd)
        out[f"basis_corr_perp_fwd_{horizon}s"] = corr_or_none(basis, perp_fwd)
        out[f"spot_perp_return_corr_{horizon}s"] = corr_or_none(spot_fwd, perp_fwd)
        # Fixed-unit conservative round trip: buy spot at ask and short perp at bid,
        # then later sell spot at bid and buy back perp at ask. This deliberately
        # includes crossing both top-of-book spreads but not depth impact.
        future_spot_bid = future_value_by_second(frame, "spot_bid", horizon)
        future_perp_ask = future_value_by_second(frame, "perp_ask", horizon)
        roundtrip = (
            future_spot_bid - frame["spot_ask"]
            + frame["perp_bid"] - future_perp_ask
        ) / frame["spot_ask"] * 10_000.0
        valid_roundtrip = roundtrip.dropna()
        out[f"conservative_roundtrip_mean_{horizon}s_bps"] = finite_or_none(valid_roundtrip.mean() if len(valid_roundtrip) else np.nan)
        out[f"conservative_roundtrip_median_{horizon}s_bps"] = finite_or_none(valid_roundtrip.median() if len(valid_roundtrip) else np.nan)
        out[f"conservative_roundtrip_positive_fraction_{horizon}s"] = finite_or_none((valid_roundtrip > 0.0).mean() if len(valid_roundtrip) else np.nan)
        out[f"executable_entry_basis_corr_roundtrip_{horizon}s"] = corr_or_none(executable_entry_basis, roundtrip)
    return out


def analyze_samevenue_microstructure(futures_paths: list[Path], spot_paths: list[Path], symbols: list[str], horizons: list[int]) -> dict:
    symbol_set = {symbol.upper() for symbol in symbols}
    futures = load_futures_rows(futures_paths, symbol_set)
    spot = load_spot_rows(spot_paths, symbol_set)
    if futures.empty or spot.empty:
        return {"research_only": True, "symbols": {}, "error": "missing futures or spot stream rows"}
    perp_ticks = futures.loc[futures["perp_mid"].notna(), ["symbol", "second", "recv_ms", "perp_bid", "perp_ask", "perp_mid", "perp_bid_usd", "perp_ask_usd", "perp_spread_bps"]]
    if len(perp_ticks):
        perp_ticks = perp_ticks.sort_values("recv_ms").groupby(["symbol", "second"], as_index=False).last()
    if "mark" in futures.columns and futures["mark"].notna().any():
        marks = futures.loc[futures["mark"].notna(), ["symbol", "second", "recv_ms", "mark", "index", "funding_rate", "next_funding_ms"]]
        marks = marks.sort_values("recv_ms").groupby(["symbol", "second"], as_index=False).last()
        merged = spot.merge(perp_ticks, on=["symbol", "second"], how="inner").merge(
            marks.drop(columns=["recv_ms"]), on=["symbol", "second"], how="left"
        )
        merged[["mark", "index", "funding_rate"]] = merged.groupby("symbol")[["mark", "index", "funding_rate"]].ffill()
    else:
        merged = spot.merge(perp_ticks, on=["symbol", "second"], how="inner")
        merged["mark"] = np.nan
        merged["index"] = np.nan
        merged["funding_rate"] = np.nan
    merged = merged.dropna(subset=["perp_mid", "spot_mid"])
    out = {}
    for symbol, group in merged.groupby("symbol"):
        out[symbol] = summarize_symbol(group, symbol, horizons)
    depth = depth_execution_summary(
        load_futures_depth_rows(futures_paths, symbol_set),
        load_spot_depth_rows(spot_paths, symbol_set),
        [1_000.0, 10_000.0, 100_000.0],
    )
    for symbol, summary in depth.items():
        out.setdefault(symbol, {"symbol": symbol}).update(summary)
    return {
        "research_only": True,
        "alignment_note": "rows are paired by integer receipt second; spot mirror rows lack exchange timestamps, so subsecond lead-lag and small basis values are alignment-contaminated",
        "execution_note": "top-book and conservative round-trip costs exclude queue position, adverse selection, depth impact, fees, funding uncertainty, corporate actions, and margin risk; fixed-unit round trips are exploratory because spot and futures rows are only paired by integer receipt second",
        "symbols": out,
    }


def expand_paths(paths: list[Path]) -> list[Path]:
    out = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted(path.glob("*.jsonl")))
        elif path.exists():
            out.append(path)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--futures-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--spot-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--symbols", default="NVDA,MU,AMD,TSLA,CRCL,SNDK,GOOGL,INTC,MRVL,EWY,SOXL,SPCX")
    parser.add_argument("--horizons", default="10,60")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    symbols = [part.strip().upper() for part in args.symbols.split(",") if part.strip()]
    horizons = [int(part) for part in args.horizons.split(",") if part.strip()]
    result = analyze_samevenue_microstructure(expand_paths(args.futures_paths), expand_paths(args.spot_paths), symbols, horizons)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
