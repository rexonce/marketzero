"""Condense raw leveraged-perp futures tapes to replay-critical rows."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SYMBOL_RE = re.compile(r'"symbol"\s*:\s*"([A-Z0-9]+)USDT"')


def compact_row(row: dict) -> dict | None:
    event = row.get("event")
    if event not in {"bookTicker", "markPriceUpdate"}:
        return None
    data = row.get("data") or {}
    if event == "bookTicker":
        compact = {"b": data.get("b"), "a": data.get("a"), "B": data.get("B"), "A": data.get("A"), "E": data.get("E")}
    else:
        compact = {"p": data.get("p"), "i": data.get("i"), "r": data.get("r"), "T": data.get("T"), "E": data.get("E")}
    return {
        "recv_unix": row.get("recv_unix"),
        "recv_utc": row.get("recv_utc"),
        "recv_ms": row.get("recv_ms"),
        "event": event,
        "symbol": row.get("symbol"),
        "data": compact,
    }


def condense_file(src: Path, dst: Path, symbols: set[str]) -> int:
    if src.resolve() == dst.resolve():
        raise ValueError("condensed output must not overwrite its raw input tape")
    count = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(src, encoding="utf-8") as inp, open(tmp, "w", encoding="utf-8") as out:
        for line in inp:
            if "bookTicker" not in line and "markPriceUpdate" not in line:
                continue
            match = SYMBOL_RE.search(line)
            if match is None or match.group(1) not in symbols:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            base = str(row.get("symbol") or "").removesuffix("USDT")
            if base not in symbols:
                continue
            compact = compact_row(row)
            if compact is not None:
                out.write(json.dumps(compact, separators=(",", ":")) + "\n")
                count += 1
    tmp.replace(dst)
    meta = {"symbols": sorted(symbols)}
    dst.with_suffix(dst.suffix + ".meta.json").write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    return count


def hourly_sources(raw_dir: Path, lookback_hours: int = 3) -> list[Path]:
    files = sorted(raw_dir.glob("binance_execution_stream_*.jsonl"))
    return files[-max(int(lookback_hours), 1):]


def condense_recent(raw_dir: Path, out_dir: Path, symbols: set[str], lookback_hours: int = 3) -> dict:
    results = []
    for src in hourly_sources(raw_dir, lookback_hours):
        dst = out_dir / src.name
        meta_path = dst.with_suffix(dst.suffix + ".meta.json")
        meta_symbols = None
        if meta_path.exists():
            try:
                meta_symbols = set(json.loads(meta_path.read_text(encoding="utf-8")).get("symbols") or [])
            except (OSError, json.JSONDecodeError):
                meta_symbols = None
        if dst.exists() and meta_symbols == symbols and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        results.append({"input": str(src), "output": str(dst), "rows": condense_file(src, dst, symbols)})
    return {"files": results, "symbols": sorted(symbols)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--lookback-hours", type=int, default=3)
    args = parser.parse_args()
    symbols = {x.strip().upper() for x in args.symbols.split(",") if x.strip()}
    print(json.dumps(condense_recent(args.raw_dir, args.out_dir, symbols, args.lookback_hours), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
