"""Causal walk-forward validation of OKX-long/Hyperliquid-short funding carry."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

LEVERAGED_OR_INVERSE = {"SOXL", "SOXS", "TQQQ", "SQQQ", "MUU", "MVLL", "INTW", "SKUU", "SKDD", "KORU", "TMF", "UVXY"}


def expected_settlement_count(start: pd.Timestamp, end: pd.Timestamp, interval_hours: int) -> int:
    """Count exact settlement boundaries strictly after start and at/before end."""
    first_epoch = int(start.timestamp() // 3600)
    last_epoch = int(end.timestamp() // 3600)
    count = 0
    for hour in range(first_epoch + 1, last_epoch + 1):
        if hour % interval_hours == 0:
            count += 1
    return count


def load_symbol_frame(symbol: str, artifact_root: Path) -> pd.DataFrame:
    lower = symbol.lower()
    okx_path = artifact_root / "okx_equity_commodity_candles" / f"{lower}usdt_4h.csv"
    hl_path = artifact_root / "hyperliquid_candles" / f"xyz_{lower}_1h.csv"
    okx_funding_path = artifact_root / "okx_equity_commodity_funding_full" / f"{lower}usdt_funding.csv"
    hl_funding_path = artifact_root / "hyperliquid_funding" / f"xyz_{lower}_funding.csv"
    if not all(path.exists() for path in [okx_path, hl_path, okx_funding_path, hl_funding_path]):
        return pd.DataFrame()

    okx = pd.read_csv(okx_path, parse_dates=["date"]).set_index("date")
    hl = pd.read_csv(hl_path)
    hl["close_time"] = pd.to_datetime(hl["t"], unit="ms") + pd.Timedelta(hours=1)
    hl_close = hl.set_index("close_time")[["c"]].rename(columns={"c": "hl_close"})
    close_times = okx.index + pd.Timedelta(hours=4)
    matched_hl = hl_close.reindex(close_times)
    frame = pd.DataFrame({"okx_close": okx["close"].to_numpy(), "hl_close": matched_hl["hl_close"].to_numpy()}, index=close_times).dropna()
    if len(frame) < 10:
        return pd.DataFrame()

    okx_funding = pd.read_csv(okx_funding_path, parse_dates=["calc_time"]).set_index("calc_time")["last_funding_rate"].astype(float)
    hl_funding_raw = pd.read_csv(hl_funding_path)
    # Hyperliquid records the settlement a few milliseconds after the exact hour.
    # Historical cache merges can contain mixed string precision, so parse leniently,
    # deduplicate by timestamp, then normalize to the settlement hour.
    hl_funding_raw["time"] = pd.to_datetime(hl_funding_raw["time"], format="mixed", errors="coerce")
    hl_funding_raw = hl_funding_raw.dropna(subset=["time"]).drop_duplicates("time", keep="last")
    hl_funding_raw["settlement_hour"] = hl_funding_raw["time"].dt.floor("h")
    hl_funding = hl_funding_raw.groupby("settlement_hour")["funding_rate"].sum().astype(float)
    price = ((frame["okx_close"] / frame["okx_close"].shift() - 1.0) - (frame["hl_close"] / frame["hl_close"].shift() - 1.0)).dropna()
    funding_values = []
    hl_values = []
    okx_values = []
    complete_values = []
    previous_positions = frame.index.get_indexer(price.index) - 1
    for pos, timestamp in zip(previous_positions, price.index):
        previous = frame.index[pos]
        in_interval_hl = hl_funding.loc[(hl_funding.index > previous) & (hl_funding.index <= timestamp)]
        in_interval_okx = okx_funding.loc[(okx_funding.index > previous) & (okx_funding.index <= timestamp)]
        expected_hl = expected_settlement_count(previous, timestamp, 1)
        expected_okx = expected_settlement_count(previous, timestamp, 8)
        interval_complete = len(in_interval_hl) == expected_hl and len(in_interval_okx) == expected_okx
        complete_values.append(interval_complete)
        hl_sum = float(in_interval_hl.sum())
        okx_sum = float(in_interval_okx.sum())
        hl_values.append(hl_sum)
        okx_values.append(okx_sum)
        # Positive perpetual funding is paid by longs and received by shorts. The
        # frozen direction is long OKX / short Hyperliquid, so net cash is HL minus OKX.
        funding_values.append(hl_sum - okx_sum)
    out = pd.DataFrame({
        "price_return": price,
        "funding_return": funding_values,
        "hl_funding": hl_values,
        "okx_funding": okx_values,
    }, index=price.index)
    basis = (frame["hl_close"] / frame["okx_close"] - 1.0) * 10_000.0
    out["basis_bps"] = basis.reindex(out.index)
    if len(basis):
        regular_index = pd.date_range(basis.index.min(), basis.index.max(), freq="4h")
        regular_basis = basis.reindex(regular_index)
        trailing_mean = regular_basis.rolling(84, min_periods=60).mean().shift(1)
        trailing_std = regular_basis.rolling(84, min_periods=60).std().shift(1)
        regular_z = (regular_basis - trailing_mean) / trailing_std.replace(0.0, np.nan)
        out["basis_z_14d"] = regular_z.reindex(out.index)
    else:
        out["basis_z_14d"] = np.nan
    if not all(complete_values):
        first_incomplete = price.index[complete_values.index(False)]
        # Preserve the causally valid pre-gap history, but discard the incomplete
        # interval and everything after it because funding cash there is unknown.
        out = out.loc[out.index < first_incomplete]
        if len(out) < 10:
            return pd.DataFrame()
    out["total_return"] = out["price_return"] + out["funding_return"]
    out["symbol"] = symbol.upper()
    return out


def load_panel(symbols: list[str], artifact_root: Path) -> dict[str, pd.DataFrame]:
    return {symbol.upper(): frame for symbol in symbols if not (frame := load_symbol_frame(symbol, artifact_root)).empty}


def trailing_metrics(history: pd.DataFrame, trailing_days: float) -> dict | None:
    if history.empty:
        return None
    elapsed_days = max((history.index[-1] - history.index[0]).total_seconds() / 86400.0, 1e-9)
    if elapsed_days < trailing_days * 0.75:
        return None
    mean_funding = float(history["funding_return"].mean())
    annualized = mean_funding * (365.0 * 6.0)  # four-hour bars
    positive_fraction = float((history["funding_return"] > 0.0).mean())
    return {"annualized_funding": annualized, "positive_fraction": positive_fraction, "bars": int(len(history))}


def select_symbols(panel: dict[str, pd.DataFrame], boundary: pd.Timestamp, trailing_days: float, max_positions: int, min_positive_fraction: float, min_basis_z: float | None = None, execution_lag_bars: int = 0) -> tuple[list[str], dict]:
    diagnostics = {}
    scored = []
    for symbol, frame in panel.items():
        if min_basis_z is not None and boundary not in frame.index:
            diagnostics[symbol] = {"status": "missing_exact_signal_close"}
            continue
        history = frame.loc[(frame.index < boundary) & (frame.index >= boundary - pd.Timedelta(days=trailing_days))]
        metrics = trailing_metrics(history, trailing_days)
        diagnostics[symbol] = metrics or {"status": "insufficient_history"}
        basis_z = None
        if boundary in frame.index and "basis_z_14d" in frame.columns:
            value = frame.loc[boundary, "basis_z_14d"]
            basis_z = None if pd.isna(value) else float(value)
        if metrics:
            metrics["basis_z_14d"] = basis_z
        if metrics and metrics["annualized_funding"] > 0.0 and metrics["positive_fraction"] >= min_positive_fraction and (min_basis_z is None or (basis_z is not None and basis_z >= min_basis_z)):
            scored.append((metrics["annualized_funding"], symbol))
    selected = [symbol for _score, symbol in sorted(scored, reverse=True)[:max_positions]]
    return selected, diagnostics


def walk_forward(panel: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp, rebalance_days: int, trailing_days: int, max_positions: int, cost_bps: float, min_positive_fraction: float, min_basis_z: float | None = None, execution_lag_bars: int = 0) -> tuple[pd.DataFrame, list[dict]]:
    if int(execution_lag_bars) < 0:
        raise ValueError("execution_lag_bars must be nonnegative")
    boundaries = list(pd.date_range(start, end, freq=f"{rebalance_days}D"))
    if not boundaries or boundaries[-1] < end:
        boundaries.append(end)
    episodes = []
    returns = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right <= left:
            continue
        selected, diagnostics = select_symbols(panel, left, trailing_days, max_positions, min_positive_fraction, min_basis_z, execution_lag_bars)
        cost_rate = cost_bps / 10_000.0
        episode = {"boundary": str(left), "exit": str(right), "selected": selected, "cash_weight": 1.0, "selection_diagnostics": diagnostics}
        if selected:
            weight = 1.0 / len(selected)
            pieces = []
            position_details = {}
            episode_index = pd.DatetimeIndex(sorted({idx for frame in panel.values() for idx in frame.loc[(frame.index > left) & (frame.index <= right)].index}))
            execution_time = left + pd.Timedelta(hours=4 * int(execution_lag_bars))
            # The ranked portfolio is fixed at the signal boundary. If a selected leg
            # cannot execute at the delayed entry close, that slot stays cash; we do not
            # use future fill knowledge to promote a lower-ranked candidate.
            for symbol in selected:
                frame = panel[symbol]
                if execution_time not in frame.index:
                    position_details[symbol] = {"status": "missing_exact_entry_close"}
                    continue
                exit_status = "complete"
                effective_right = right
                if right not in frame.index:
                    available = frame.loc[(frame.index > execution_time) & (frame.index <= right)].index
                    if len(available) == 0:
                        position_details[symbol] = {"status": "missing_forward_bars"}
                        continue
                    effective_right = available[-1]
                    exit_status = "partial_mark_to_last_available_close"
                active = frame.loc[(frame.index > execution_time) & (frame.index <= effective_right)]
                if active.empty:
                    position_details[symbol] = {"status": "missing_forward_bars"}
                    continue
                piece = (active["total_return"] * weight).reindex(episode_index, fill_value=0.0)
                pieces.append(piece)
                position_details[symbol] = {
                    "status": exit_status,
                    "execution_time": str(execution_time),
                    "bars": int(len(active)),
                    "price_bps": float(active["price_return"].sum() * 10_000.0),
                    "funding_bps": float(active["funding_return"].sum() * 10_000.0),
                    "total_before_cost_bps": float(active["total_return"].sum() * 10_000.0),
                }
            if pieces:
                gross = pd.concat(pieces, axis=1).sum(axis=1)
                # Conservative full-round-trip charge at every episode boundary, even when
                # a name persists. This overstates turnover but avoids understating cost.
                deployed = weight * sum(1 for detail in position_details.values() if detail.get("bars"))
                cost_drag = cost_rate * deployed
                net = gross.copy()
                if len(net):
                    net.iloc[0] -= cost_drag
                returns.append(net)
                episode.update({"position_details": position_details, "cost_bps": cost_drag * 10_000.0, "gross_bps": float(gross.sum() * 10_000.0), "net_bps": float(net.sum() * 10_000.0)})
            else:
                cash_index = sorted({idx for frame in panel.values() for idx in frame.loc[(frame.index > left) & (frame.index <= right)].index})
                if cash_index:
                    returns.append(pd.Series(0.0, index=pd.DatetimeIndex(cash_index)))
                episode.update({"position_details": position_details, "cost_bps": 0.0, "gross_bps": 0.0, "net_bps": 0.0})
        else:
            cash_index = sorted({idx for frame in panel.values() for idx in frame.loc[(frame.index > left) & (frame.index <= right)].index})
            if cash_index:
                returns.append(pd.Series(0.0, index=pd.DatetimeIndex(cash_index)))
            episode.update({"position_details": {}, "cost_bps": 0.0, "gross_bps": 0.0, "net_bps": 0.0})
        episodes.append(episode)
    if returns:
        series = pd.concat(returns).sort_index()
        series = series.groupby(series.index).sum()
    else:
        series = pd.Series(dtype=float)
    return series, episodes


def summarize_series(series: pd.Series) -> dict:
    if series.empty:
        return {"status": "empty"}
    elapsed_days = max((series.index[-1] - series.index[0]).total_seconds() / 86400.0, 1e-9)
    total = float(series.sum())
    annualized_simple = total / elapsed_days * 365.0
    std = float(series.std())
    sharpe = float(series.mean() / std * np.sqrt(365.0 * 6.0)) if std > 0 else None
    equity_values = np.concatenate([[1.0], (1.0 + series).cumprod().to_numpy()])
    peaks = np.maximum.accumulate(equity_values)
    drawdown = float(np.min(equity_values / peaks - 1.0))
    return {
        "status": "ok",
        "bars": int(len(series)),
        "elapsed_days": elapsed_days,
        "total_return": total,
        "total_bps": total * 10_000.0,
        "annualized_simple": annualized_simple,
        "annualized_pct": annualized_simple * 100.0,
        "sharpe": sharpe,
        "max_drawdown": drawdown,
        "positive_bar_fraction": float((series > 0.0).mean()),
    }


def discover_symbols(artifact_root: Path) -> list[str]:
    out = []
    for path in sorted((artifact_root / "okx_equity_commodity_candles").glob("*usdt_4h.csv")):
        symbol = path.name.removesuffix("usdt_4h.csv").upper()
        if symbol not in LEVERAGED_OR_INVERSE:
            out.append(symbol)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts"))
    parser.add_argument("--symbols", nargs="*")
    parser.add_argument("--rebalance-days", type=int, default=7)
    parser.add_argument("--trailing-days", type=int, default=14)
    parser.add_argument("--max-positions", type=int, default=3)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--min-positive-fraction", type=float, default=0.7)
    parser.add_argument("--min-basis-z", type=float)
    parser.add_argument("--execution-lag-bars", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    symbols = [x.upper() for x in args.symbols] if args.symbols else discover_symbols(args.artifact_root)
    panel = load_panel(symbols, args.artifact_root)
    if not panel:
        raise ValueError("no overlapping cross-venue symbols")
    common_start = max(frame.index[0] for frame in panel.values()) + pd.Timedelta(days=args.trailing_days)
    # Symbols may have different valid end times after funding-gap truncation. Use the
    # latest available end; symbols whose histories stop earlier simply become ineligible
    # or are marked partial instead of shortening the whole portfolio validation.
    common_end = max(frame.index[-1] for frame in panel.values())
    series, episodes = walk_forward(panel, common_start, common_end, args.rebalance_days, args.trailing_days, args.max_positions, args.cost_bps, args.min_positive_fraction, args.min_basis_z, args.execution_lag_bars)
    symbol_summary = {}
    for symbol, frame in panel.items():
        days = max((frame.index[-1] - frame.index[0]).total_seconds() / 86400.0, 1e-9)
        symbol_summary[symbol] = {
            "bars": int(len(frame)),
            "price_bps": float(frame["price_return"].sum() * 10_000.0),
            "funding_bps": float(frame["funding_return"].sum() * 10_000.0),
            "total_before_cost_bps": float(frame["total_return"].sum() * 10_000.0),
            "funding_annualized_pct": float(frame["funding_return"].sum() / days * 365.0 * 100.0),
            "total_annualized_pct": float(frame["total_return"].sum() / days * 365.0 * 100.0),
        }
    weighted_funding_bps = 0.0
    weighted_price_bps = 0.0
    for episode in episodes:
        count = len(episode.get("selected") or [])
        if count:
            weighted_funding_bps += sum((detail.get("funding_bps") or 0.0) / count for detail in episode.get("position_details", {}).values())
            weighted_price_bps += sum((detail.get("price_bps") or 0.0) / count for detail in episode.get("position_details", {}).values())
    payload = {
        "research_only": True,
        "live_trading_authorized": False,
        "walk_forward_decomposition": {
            "funding_bps_before_cost": weighted_funding_bps,
            "price_bps": weighted_price_bps,
            "gross_bps": weighted_funding_bps + weighted_price_bps,
        },
        "parameters": vars(args) | {"artifact_root": str(args.artifact_root), "out": str(args.out)},
        "symbols_loaded": sorted(panel),
        "validation_start": str(common_start),
        "validation_end": str(common_end),
        "walk_forward": summarize_series(series),
        "episodes": episodes,
        "continuous_symbol_summary": symbol_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload["walk_forward"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
