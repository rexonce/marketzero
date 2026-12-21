"""Condense raw Binance public tapes to the symbols/fields needed for forward replay."""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from pathlib import Path


def expand(values: list[str]) -> list[Path]:
    out = []
    for value in values:
        matches = sorted(glob.glob(value))
        out.extend(Path(item) for item in (matches or [value]))
    return [path for path in out if path.exists()]


def open_jsonl(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def condensed_output_path(out_dir: Path, src: Path) -> Path:
    name = src.name[:-3] if src.name.endswith(".gz") else src.name
    return out_dir / name


def condense_futures_file(src: Path, dst: Path, symbols: set[str]) -> int:
    count = 0
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open_jsonl(src) as inp, open(tmp, "w", encoding="utf-8") as out:
        for line in inp:
            if "bookTicker" in line:
                event = "bookTicker"
            elif "markPriceUpdate" in line:
                event = "markPriceUpdate"
            else:
                continue
            try:
                row = json.loads(line)
                symbol = str(row.get("symbol", "")).removesuffix("USDT")
                if symbol not in symbols or row.get("event") != event:
                    continue
                data = row.get("data") or {}
                if event == "bookTicker":
                    compact = {"b": data.get("b"), "a": data.get("a"), "B": data.get("B"), "A": data.get("A"), "E": data.get("E")}
                else:
                    compact = {"p": data.get("p"), "i": data.get("i"), "r": data.get("r"), "T": data.get("T"), "E": data.get("E")}
                small = {"recv_unix": row.get("recv_unix"), "recv_utc": row.get("recv_utc"), "event": event, "symbol": row.get("symbol"), "data": compact}
                out.write(json.dumps(small, separators=(",", ":")) + "\n")
                count += 1
            except Exception:
                continue
    tmp.replace(dst)
    return count


def condense_spot_file(src: Path, dst: Path, symbols: set[str]) -> int:
    count = 0
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open_jsonl(src) as inp, open(tmp, "w", encoding="utf-8") as out:
        for line in inp:
            if "spot_book_ticker" not in line:
                continue
            try:
                row = json.loads(line)
                available = row.get("symbols") or {}
                for symbol in sorted(symbols & set(available)):
                    data = available[symbol]
                    compact = {
                        "bid": data.get("bid"), "ask": data.get("ask"),
                        "bid_qty": data.get("bid_qty"), "ask_qty": data.get("ask_qty"),
                        "mid": data.get("mid"), "spread_bps": data.get("spread_bps"),
                    }
                    small = {"recv_ms": row.get("recv_ms"), "ts": row.get("ts"), "type": "spot_book_ticker", "symbols": {symbol: compact}}
                    out.write(json.dumps(small, separators=(",", ":")) + "\n")
                    count += 1
            except Exception:
                continue
    tmp.replace(dst)
    return count


def should_refresh(src: Path, dst: Path, refresh_current: bool) -> bool:
    if not dst.exists():
        return True
    if src.name.endswith(".gz"):
        return src.stat().st_mtime > dst.stat().st_mtime
    return refresh_current and src.stat().st_mtime > dst.stat().st_mtime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", required=True, help="comma-separated base symbols such as NVDA,CRCL")
    parser.add_argument("--futures-paths", nargs="+", required=True)
    parser.add_argument("--spot-paths", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--refresh-current", action="store_true", help="rewrite outputs whose raw inputs changed; use for the active hourly file")
    args = parser.parse_args()
    symbols = {item.strip().upper() for item in args.symbols.split(",") if item.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for src in expand(args.futures_paths):
        dst = condensed_output_path(args.out_dir, src)
        if should_refresh(src, dst, args.refresh_current):
            results.append({"input": str(src), "output": str(dst), "rows": condense_futures_file(src, dst, symbols)})
    for src in expand(args.spot_paths):
        dst = condensed_output_path(args.out_dir, src)
        if should_refresh(src, dst, args.refresh_current):
            results.append({"input": str(src), "output": str(dst), "rows": condense_spot_file(src, dst, symbols)})
    print(json.dumps({"research_only": True, "symbols": sorted(symbols), "files": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
