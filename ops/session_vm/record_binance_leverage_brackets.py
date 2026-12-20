"""Append public Binance leverage-bracket snapshots used to derive impact margin notional."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

DEFAULT_SYMBOLS = {
    "SKDDUSDT", "SKUUUSDT", "SOXLUSDT", "SOXSUSDT", "TQQQUSDT", "SQQQUSDT",
    "INTCUSDT", "INTWUSDT", "MRVLUSDT", "MVLLUSDT", "MUUUSDT", "MUUSDT",
    "SNDKUSDT", "SNXXUSDT", "QQQUSDT", "SKHYUSDT",
}


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat().replace("+00:00", "Z")

BRACKETS_URL = "https://www.binance.com/bapi/futures/v1/friendly/future/common/brackets"


def leverage_snapshot(symbols: set[str], timeout: float = 20.0) -> dict:
    response = requests.get(BRACKETS_URL, timeout=timeout, headers={"user-agent": "Mozilla/5.0"})
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "000000":
        raise ValueError(f"unexpected brackets response code: {payload.get('code')}")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    out = {}
    for item in payload.get("data", {}).get("brackets", []):
        symbol = str(item.get("symbol"))
        if symbol not in symbols:
            continue
        first = next((row for row in item.get("riskBrackets", []) if int(row.get("bracketSeq") or 0) == 1), None)
        if first is None:
            continue
        max_leverage = float(first["maxOpenPosLeverage"])
        out[symbol] = {
            "max_open_pos_leverage": max_leverage,
            "imn_usd": 200.0 * max_leverage,
            "bracket_update_ms": int(item.get("updateTime") or 0),
            "bracket_notional_cap_usd": float(first.get("bracketNotionalCap") or 0.0),
        }
    row = {
        "event_type": "binance_leverage_bracket_snapshot_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "captured_ms": now_ms,
        "captured_utc": iso_ms(now_ms),
        "source_url": BRACKETS_URL,
        "symbols": out,
        "missing_symbols": sorted(symbols - set(out)),
    }
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    row["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def append_snapshot(path: Path, row: dict) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in reversed(handle.read().splitlines()):
                try:
                    old = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if old.get("event_type") != row.get("event_type"):
                    continue
                comparable_old = {k: v for k, v in old.items() if k not in {"captured_ms", "captured_utc", "sha256"}}
                comparable_new = {k: v for k, v in row.items() if k not in {"captured_ms", "captured_utc", "sha256"}}
                if comparable_old == comparable_new:
                    return False
                break
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_leverage_bracket_snapshots.jsonl"))
    parser.add_argument("--symbols", nargs="*", default=sorted(DEFAULT_SYMBOLS))
    args = parser.parse_args()
    row = leverage_snapshot(set(args.symbols))
    appended = append_snapshot(args.output, row)
    print(json.dumps({"appended": appended, "sha256": row["sha256"], "symbols": len(row["symbols"]), "missing": row["missing_symbols"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
