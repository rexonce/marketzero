"""Reconstruct one leveraged-bStock distribution carry event from public archives.

This is a candle-close diagnostic, not executable-order validation.  It is
useful because it separates the distribution credit from basis movement and
funding cash after the fact.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests


def parse_ms(value) -> int:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def zipped_csv(url: str) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    raw = archive.read(archive.namelist()[0])
    first = raw.decode().splitlines()[0]
    has_header = not first.split(",", 1)[0].replace(".", "", 1).isdigit()
    frame = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if not has_header:
        if frame.shape[1] >= 12:
            frame = frame.iloc[:, :12]
            frame.columns = [
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
            ]
        elif frame.shape[1] >= 3:
            frame.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"] + list(frame.columns[3:])
    time_col = "open_time" if "open_time" in frame.columns else "calc_time"
    if pd.api.types.is_numeric_dtype(frame[time_col]) and frame[time_col].max() > 1e14:
        frame[time_col] = frame[time_col] // 1000
    return frame


def kline_url(symbol: str, market: str, day: str) -> str:
    if market == "spot":
        return f"https://data.binance.vision/data/spot/daily/klines/{symbol}/1m/{symbol}-1m-{day}.zip"
    return f"https://data.binance.vision/data/futures/um/daily/klines/{symbol}/1m/{symbol}-1m-{day}.zip"


def load_klines(symbol: str, market: str, days: list[str]) -> pd.DataFrame:
    frames = []
    for day in days:
        frame = zipped_csv(kline_url(symbol, market, day))
        frame["dt"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values("open_time").reset_index(drop=True)


def close_at_or_before(frame: pd.DataFrame, target_ms: int) -> dict:
    # A one-minute candle close is not knowable until the next candle boundary.
    rows = frame.loc[frame["open_time"].astype("int64") + 60_000 <= int(target_ms)]
    if rows.empty:
        raise ValueError("no closed candle at or before target")
    row = rows.iloc[-1]
    return {"close": float(row["close"]), "open_time_ms": int(row["open_time"]), "open_time_utc": iso_ms(int(row["open_time"]))}


def funding_rows_in_window(funding: pd.DataFrame, entry_ms: int, exit_ms: int) -> list[dict]:
    rows = []
    for _, row in funding.iterrows():
        calc_ms = int(row["calc_time"])
        if int(entry_ms) < calc_ms <= int(exit_ms):
            rows.append({"calc_time_ms": calc_ms, "calc_time_utc": iso_ms(calc_ms), "funding_rate": float(row["last_funding_rate"])})
    return rows


def exact_event_ratio(exact_rows: list[dict], symbol: str, entry_ms: int, exit_ms: int) -> tuple[float | None, dict | None]:
    candidates = []
    for row in exact_rows:
        if row.get("event_type") != "bstock_multiplier_exact_event" or row.get("symbol") != symbol:
            continue
        effective_ms = int(float(row.get("effective_at_unix") or 0) * 1000)
        if int(entry_ms) < effective_ms <= int(exit_ms):
            candidates.append((effective_ms, row))
    if not candidates:
        return None, None
    effective_ms, row = sorted(candidates)[0]
    ratio = float(row["new_multiplier"]) / float(row["old_multiplier"]) - 1.0
    return ratio, {**row, "effective_ms": effective_ms}


def reconstruct_event(
    symbol: str,
    spot: pd.DataFrame,
    perp: pd.DataFrame,
    funding: pd.DataFrame,
    entry_ms: int,
    exit_ms: int,
    multiplier_ratio: float | None,
    notional_usd: float = 1000.0,
) -> dict:
    spot_entry = close_at_or_before(spot, entry_ms)
    spot_exit = close_at_or_before(spot, exit_ms)
    perp_entry = close_at_or_before(perp, entry_ms)
    perp_exit = close_at_or_before(perp, exit_ms)
    spot_qty = float(notional_usd) / spot_entry["close"]
    perp_qty = float(notional_usd) / perp_entry["close"]
    ratio = float(multiplier_ratio or 0.0)
    spot_no_multiplier_usd = spot_qty * spot_exit["close"] - float(notional_usd)
    spot_exact_usd = spot_qty * (1.0 + ratio) * spot_exit["close"] - float(notional_usd)
    perp_usd = perp_qty * (perp_entry["close"] - perp_exit["close"])
    funding_cash_usd = 0.0
    funding_rows = []
    for row in funding_rows_in_window(funding, entry_ms, exit_ms):
        settle_price = close_at_or_before(perp, row["calc_time_ms"])["close"]
        cash = perp_qty * settle_price * float(row["funding_rate"])
        funding_cash_usd += cash
        funding_rows.append({**row, "settlement_perp_close": settle_price, "cash_usd": cash})
    gross_no_multiplier = spot_no_multiplier_usd + perp_usd + funding_cash_usd
    gross_exact = spot_exact_usd + perp_usd + funding_cash_usd
    return {
        "symbol": symbol,
        "entry_time_utc": iso_ms(entry_ms),
        "exit_time_utc": iso_ms(exit_ms),
        "notional_usd_per_leg": float(notional_usd),
        "spot_entry": spot_entry,
        "spot_exit": spot_exit,
        "perp_entry": perp_entry,
        "perp_exit": perp_exit,
        "basis_entry_bp": (perp_entry["close"] / spot_entry["close"] - 1.0) * 10_000.0,
        "basis_exit_bp": (perp_exit["close"] / spot_exit["close"] - 1.0) * 10_000.0,
        "spot_return_bp": (spot_exit["close"] / spot_entry["close"] - 1.0) * 10_000.0,
        "perp_return_bp": (perp_exit["close"] / perp_entry["close"] - 1.0) * 10_000.0,
        "spot_qty_ui": spot_qty,
        "perp_qty": perp_qty,
        "multiplier_ratio": ratio,
        "funding_rows": funding_rows,
        "funding_cash_usd": funding_cash_usd,
        "spot_no_multiplier_usd": spot_no_multiplier_usd,
        "spot_exact_multiplier_usd": spot_exact_usd,
        "perp_hedge_usd": perp_usd,
        "gross_no_multiplier_usd": gross_no_multiplier,
        "gross_exact_multiplier_usd": gross_exact,
        "gross_no_multiplier_bp": gross_no_multiplier / float(notional_usd) * 10_000.0,
        "gross_exact_multiplier_bp": gross_exact / float(notional_usd) * 10_000.0,
        "after_fixed_roundtrip_fee_28bp_exact_bp": gross_exact / float(notional_usd) * 10_000.0 - 28.0,
        "diagnostic_note": "minute-close reconstruction; excludes live spread/depth impact and is not executable-order proof",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--spot-symbol")
    parser.add_argument("--perp-symbol")
    parser.add_argument("--entry-utc", required=True)
    parser.add_argument("--exit-utc", required=True)
    parser.add_argument("--multiplier-ratio", type=float)
    parser.add_argument("--exact-event-path", type=Path)
    parser.add_argument("--notional-usd", type=float, default=1000.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    symbol = args.symbol.upper()
    spot_symbol = (args.spot_symbol or f"{symbol}BUSDT").upper()
    perp_symbol = (args.perp_symbol or f"{symbol}USDT").upper()
    entry_ms = parse_ms(args.entry_utc)
    exit_ms = parse_ms(args.exit_utc)
    start_day = datetime.fromtimestamp(entry_ms / 1000.0, tz=timezone.utc).date()
    end_day = datetime.fromtimestamp(exit_ms / 1000.0, tz=timezone.utc).date()
    days = []
    cursor = start_day
    while cursor <= end_day:
        days.append(cursor.isoformat())
        cursor += timedelta(days=1)
    spot = load_klines(spot_symbol, "spot", days)
    perp = load_klines(perp_symbol, "futures", days)
    month = datetime.fromtimestamp(entry_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m")
    funding_url = (
        "https://data.binance.vision/data/futures/um/monthly/fundingRate/"
        f"{perp_symbol}/{perp_symbol}-fundingRate-{month}.zip"
    )
    funding = zipped_csv(funding_url)
    ratio = args.multiplier_ratio
    exact_event = None
    if ratio is None and args.exact_event_path is not None:
        ratio, exact_event = exact_event_ratio(read_jsonl(args.exact_event_path), symbol, entry_ms, exit_ms)
    result = reconstruct_event(symbol, spot, perp, funding, entry_ms, exit_ms, ratio, args.notional_usd)
    result["spot_symbol"] = spot_symbol
    result["perp_symbol"] = perp_symbol
    result["funding_source_url"] = funding_url
    if exact_event is not None:
        result["exact_multiplier_event"] = exact_event
    output = json.dumps(result, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(output + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
