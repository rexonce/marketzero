"""Historical Binance-bStock/Hyperliquid dividend-compensation event study.

This is an ex-post measurement tool, not a validation of dividend alpha. It compares
event-window hedge residuals with nearby no-event control windows because raw hedge
returns already contain structural funding and ordinary basis noise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_spot_frame(root: Path, symbol: str) -> pd.DataFrame:
    path = root / "binance_bstock_candles" / f"{symbol.lower()}busdt_1h.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame["time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    return frame.set_index("time").sort_index()


def load_hl_frame(root: Path, symbol: str) -> pd.DataFrame:
    path = root / "hyperliquid_candles" / f"xyz_{symbol.lower()}_1h.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame["time"] = pd.to_datetime(frame["t"], unit="ms", utc=True)
    return frame.set_index("time").sort_index()


def load_funding_frame(root: Path, symbol: str) -> pd.DataFrame:
    path = root / "hyperliquid_funding" / f"xyz_{symbol.lower()}_funding.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.set_index("time").sort_index()
    frame["funding_rate"] = pd.to_numeric(frame["funding_rate"], errors="coerce")
    frame["premium"] = pd.to_numeric(frame.get("premium"), errors="coerce")
    return frame.dropna(subset=["funding_rate"])


def value_at_or_after(frame: pd.DataFrame, column: str, target: pd.Timestamp, tolerance: pd.Timedelta = pd.Timedelta(hours=1)) -> float | None:
    if frame.empty:
        return None
    pos = frame.index.searchsorted(target)
    if pos >= len(frame.index):
        return None
    timestamp = frame.index[pos]
    if timestamp - target > tolerance:
        return None
    value = frame.iloc[pos][column]
    if isinstance(value, pd.Series):
        value = value.iloc[-1]
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def evaluate_window(
    spot: pd.DataFrame,
    hl: pd.DataFrame,
    funding: pd.DataFrame,
    entry: pd.Timestamp,
    exit: pd.Timestamp,
) -> dict | None:
    spot_entry = value_at_or_after(spot, "close", entry)
    spot_exit = value_at_or_after(spot, "close", exit)
    hl_entry = value_at_or_after(hl, "c", entry)
    hl_exit = value_at_or_after(hl, "c", exit)
    if None in (spot_entry, spot_exit, hl_entry, hl_exit):
        return None
    funding_rows = funding.loc[(funding.index > entry) & (funding.index <= exit)] if len(funding) else pd.DataFrame()
    funding_bp = float(funding_rows["funding_rate"].sum() * 10_000.0) if len(funding_rows) else 0.0
    # Long spot plus short perp price PnL for a fixed unit quantity, normalized by
    # entry spot notional. Positive funding is received by the short perp.
    price_bp = ((spot_exit - spot_entry) + (hl_entry - hl_exit)) / spot_entry * 10_000.0
    return {
        "entry_price": spot_entry,
        "price_bp": price_bp,
        "funding_bp": funding_bp,
        "total_bp": price_bp + funding_bp,
        "funding_rows": int(len(funding_rows)),
    }


def summarize_numeric(rows: list[dict], columns: list[str]) -> dict:
    frame = pd.DataFrame(rows)
    out = {}
    for column in columns:
        series = pd.to_numeric(frame.get(column), errors="coerce").dropna() if len(frame) else pd.Series(dtype=float)
        if not len(series):
            continue
        item = {
            "n": int(len(series)),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "positive_fraction": float((series > 0).mean()),
        }
        if len(series) > 1:
            item["standard_error_mean"] = float(series.std(ddof=1) / np.sqrt(len(series)))
        out[column] = item
    return out


def analyze_dividend_events(
    events: list[dict],
    root: Path,
    *,
    entry_hours: float = -24.0,
    exit_hours: float = 24.0,
    control_shift_days: tuple[int, ...] = (-7, 7),
) -> dict:
    rows = []
    missing = []
    for event in events:
        symbol = str(event.get("symbol") or "").upper()
        amount = event.get("cash_amount_usd", event.get("dividend_rate_usd"))
        if not symbol or amount is None or not event.get("ex_date"):
            continue
        spot = load_spot_frame(root, symbol)
        hl = load_hl_frame(root, symbol)
        funding = load_funding_frame(root, symbol)
        if spot.empty or hl.empty:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "missing spot or Hyperliquid candles"})
            continue
        # Binance's published TradFi dividend processing is at 01:00 UTC on the ex-date.
        reference = pd.Timestamp(str(event["ex_date"]), tz="UTC") + pd.Timedelta(hours=1)
        entry = reference + pd.Timedelta(hours=float(entry_hours))
        exit = reference + pd.Timedelta(hours=float(exit_hours))
        event_window = evaluate_window(spot, hl, funding, entry, exit)
        if event_window is None:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "incomplete event-window candles"})
            continue
        dividend_bp = float(amount) / float(event_window["entry_price"]) * 10_000.0
        controls = []
        for shift in control_shift_days:
            control = evaluate_window(
                spot, hl, funding,
                entry + pd.Timedelta(days=int(shift)),
                exit + pd.Timedelta(days=int(shift)),
            )
            if control is not None:
                controls.append(control)
        control_total = float(np.mean([row["total_bp"] for row in controls])) if controls else None
        excess_before_dividend = None if control_total is None else event_window["total_bp"] - control_total
        row = {
            "symbol": symbol,
            "ex_date": str(event["ex_date"]),
            "cash_amount_usd": float(amount),
            "dividend_yield_at_entry_bp": dividend_bp,
            "event_price_bp": event_window["price_bp"],
            "event_funding_bp": event_window["funding_bp"],
            "event_total_bp": event_window["total_bp"],
            "event_funding_rows": event_window["funding_rows"],
            "control_total_bp": control_total,
            "control_count": len(controls),
            "excess_before_dividend_bp": excess_before_dividend,
        }
        if excess_before_dividend is not None:
            row["net70_excess_bp"] = excess_before_dividend + 0.7 * dividend_bp
            row["gross_excess_bp"] = excess_before_dividend + dividend_bp
        rows.append(row)
    columns = [
        "event_total_bp", "control_total_bp", "excess_before_dividend_bp",
        "net70_excess_bp", "gross_excess_bp",
    ]
    return {
        "event_type": "binance_hyperliquid_dividend_compensation_event_study",
        "research_only": True,
        "live_trading_authorized": False,
        "parameters": {
            "entry_hours": float(entry_hours),
            "exit_hours": float(exit_hours),
            "control_shift_days": list(control_shift_days),
            "reference_time": "01:00 UTC on the ex-date, matching Binance's published TradFi processing convention",
        },
        "causal_note": "candle-open event measurement is idealized historical evidence, not executable proof; control windows remove part of structural funding and ordinary basis noise but do not remove corporate-action clustering or selection effects",
        "events": rows,
        "missing": missing,
        "summary": summarize_numeric(rows, columns),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = analyze_dividend_events(read_jsonl(args.events), args.artifact_root)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        if args.out.resolve() == args.events.resolve():
            raise ValueError("--out must not overwrite immutable event inputs")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
