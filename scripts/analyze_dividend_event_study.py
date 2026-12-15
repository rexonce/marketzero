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

from scripts.freeze_dividend_event_shadow import event_reference_time

# Product-type classification is conservative for the tokenized-equity universe.
# Rows for these symbols require an explicit venue processing timestamp because
# their distribution adjustment can differ from ordinary operating-company equity.
ETF_OR_FUND_SYMBOLS = {
    "AGPU", "DRAM", "EWJ", "EWT", "EWY", "EWZ", "IGV", "INTW", "IWM",
    "KORU", "MVLL", "MUU", "QQQ", "SKDD", "SKUU", "SMH", "SNXX", "SOXL",
    "SOXS", "SOXX", "SPCX", "SPY", "SQQQ", "TMF", "TQQQ", "UVXY",
}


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


def close_at_or_before_boundary(frame: pd.DataFrame, column: str, target: pd.Timestamp, tolerance: pd.Timedelta = pd.Timedelta(hours=1)) -> float | None:
    """Latest fully closed hourly candle value causally available at a boundary.

    Candle files are indexed by opening time. At an exact hourly boundary the
    candle opening at that boundary closes one hour in the future, so the
    correct boundary price is the close of the preceding candle.
    """
    if frame.empty:
        return None
    pos = int(frame.index.searchsorted(target, side="right")) - 1
    timestamp = None
    close_time = None
    while pos >= 0:
        timestamp = frame.index[pos]
        close_time = timestamp + pd.Timedelta(hours=1)
        if close_time <= target:
            break
        pos -= 1
    if pos < 0 or close_time is None or target - close_time > tolerance:
        return None
    value = frame.iloc[pos][column]
    if isinstance(value, pd.Series):
        value = value.iloc[-1]
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def expected_hourly_settlements(entry: pd.Timestamp, exit: pd.Timestamp) -> list[pd.Timestamp]:
    """Settlements for a hedge entered at entry and exited before exit's settlement.

    The boundary convention is consistent at both ends: the position is open for
    the settlement at the entry boundary, but not for the settlement at the exit
    boundary. Hyperliquid's recorded payment rows can be milliseconds after the
    canonical hour, so matching uses a small tolerance around these canonical times.
    """
    first = entry.floor("1h")
    if first < entry:
        first += pd.Timedelta(hours=1)
    out = []
    cursor = first
    while cursor < exit:
        out.append(cursor)
        cursor += pd.Timedelta(hours=1)
    return out


def settlement_rows(funding: pd.DataFrame, entry: pd.Timestamp, exit: pd.Timestamp) -> tuple[list[tuple[pd.Timestamp, float]], list[str]]:
    rows = []
    missing = []
    if funding.empty:
        return rows, [str(ts) for ts in expected_hourly_settlements(entry, exit)]
    for ts in expected_hourly_settlements(entry, exit):
        distances = np.abs((funding.index - ts).total_seconds())
        matches = funding.loc[distances <= 2.0]
        if matches.empty:
            missing.append(str(ts))
            continue
        rows.append((ts, float(matches.iloc[-1]["funding_rate"])))
    return rows, missing


def evaluate_window(
    spot: pd.DataFrame,
    hl: pd.DataFrame,
    funding: pd.DataFrame,
    entry: pd.Timestamp,
    exit: pd.Timestamp,
) -> dict | None:
    spot_entry = close_at_or_before_boundary(spot, "close", entry)
    spot_exit = close_at_or_before_boundary(spot, "close", exit)
    hl_entry = close_at_or_before_boundary(hl, "c", entry)
    hl_exit = close_at_or_before_boundary(hl, "c", exit)
    if None in (spot_entry, spot_exit, hl_entry, hl_exit):
        return None
    rows, missing = settlement_rows(funding, entry, exit)
    if missing:
        return {
            "incomplete": True,
            "missing_funding_settlements": missing,
            "funding_rows": int(len(rows)),
        }
    funding_bp = 0.0
    for settlement, rate in rows:
        perp_mark = close_at_or_before_boundary(hl, "c", settlement)
        if perp_mark is None or perp_mark <= 0.0:
            return {
                "incomplete": True,
                "missing_funding_settlements": [str(settlement) + ":perp_mark"],
                "funding_rows": int(len(rows)),
            }
        # Normalize a fixed unit quantity by entry spot notional. Funding is
        # charged on the perp's settlement value, not on the entry spot price.
        funding_bp += (perp_mark / spot_entry) * rate * 10_000.0
    # Long spot plus short perp price PnL for a fixed unit quantity, normalized by
    # entry spot notional. Positive funding is received by the short perp.
    price_bp = ((spot_exit - spot_entry) + (hl_entry - hl_exit)) / spot_entry * 10_000.0
    return {
        "entry_price": spot_entry,
        "entry_hl_price": hl_entry,
        "price_bp": price_bp,
        "funding_bp": funding_bp,
        "total_bp": price_bp + funding_bp,
        "funding_rows": int(len(rows)),
        "incomplete": False,
    }


def summarize_numeric(rows: list[dict], columns: list[str]) -> dict:
    frame = pd.DataFrame(rows)
    out = {}
    for column in columns:
        if not len(frame) or column not in frame:
            continue
        series = pd.to_numeric(frame[column], errors="coerce").dropna()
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
    grouped = {}
    for item in events:
        key = (str(item.get("symbol") or "").upper(), str(item.get("ex_date") or ""))
        if key[0] and key[1]:
            grouped.setdefault(key, []).append(item)

    def capture_order(item: dict) -> str:
        return str(item.get("captured_utc", ""))

    deduped = []
    for key in sorted(grouped):
        items = grouped[key]
        usable = [item for item in items if item.get("cash_amount_usd", item.get("dividend_rate_usd")) is not None]
        pool = usable if usable else items
        chosen = dict(max(enumerate(pool), key=lambda pair: (capture_order(pair[1]), pair[0]))[1])
        # Amount revision recency and venue-timing metadata can arrive in
        # different captures of the same economic event. Keep the latest usable
        # amount while preserving any explicitly supplied processing timestamp.
        already_timed = bool(chosen.get("reference_time_utc") or chosen.get("process_time_utc"))
        for field in ("reference_time_utc", "process_time_utc"):
            timed = [item for item in items if item.get(field)]
            if not already_timed and not chosen.get(field) and timed:
                chosen[field] = max(enumerate(timed), key=lambda pair: (capture_order(pair[1]), pair[0]))[1][field]
        deduped.append(chosen)
    rows = []
    missing = []
    for event in deduped:
        symbol = str(event.get("symbol") or "").upper()
        amount = event.get("cash_amount_usd", event.get("dividend_rate_usd"))
        if amount is None:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "missing dividend rate"})
            continue
        spot = load_spot_frame(root, symbol)
        hl = load_hl_frame(root, symbol)
        funding = load_funding_frame(root, symbol)
        if spot.empty or hl.empty:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "missing spot or Hyperliquid candles"})
            continue
        has_explicit_time = bool(event.get("reference_time_utc") or event.get("process_time_utc"))
        if symbol in ETF_OR_FUND_SYMBOLS and not has_explicit_time:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "unknown ETF/fund venue processing time"})
            continue
        reference_text = event_reference_time(event)
        if reference_text is None:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "unknown venue processing time"})
            continue
        reference = pd.Timestamp(reference_text)
        entry = reference + pd.Timedelta(hours=float(entry_hours))
        exit = reference + pd.Timedelta(hours=float(exit_hours))
        event_window = evaluate_window(spot, hl, funding, entry, exit)
        if event_window is None:
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "incomplete event-window candles"})
            continue
        if event_window.get("incomplete"):
            missing.append({"symbol": symbol, "ex_date": event.get("ex_date"), "reason": "incomplete funding coverage", "missing_funding_settlements": event_window.get("missing_funding_settlements", [])})
            continue
        dividend_bp = float(amount) / float(event_window["entry_price"]) * 10_000.0
        controls = []
        for shift in control_shift_days:
            control = evaluate_window(
                spot, hl, funding,
                entry + pd.Timedelta(days=int(shift)),
                exit + pd.Timedelta(days=int(shift)),
            )
            if control is not None and not control.get("incomplete"):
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
            "reference_time": "20:00 ET on ex-date minus one for ordinary US equities, converted through America/New_York; explicit venue process times take precedence",
        },
        "causal_note": "candle-open event measurement is idealized historical evidence, not executable proof; boundary pricing assumes entry before the entry settlement and exit before the exit settlement consistently; control windows remove part of structural funding and ordinary basis noise but do not remove corporate-action clustering or selection effects",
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
