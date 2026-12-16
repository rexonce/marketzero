"""Record official issuer daily holdings for leveraged-ETF research.

Public research measurement only: no credentials and no trading.  The parsers
infer net assets from the issuer-provided percentage-of-NAV fields rather than
summing collateral assets, because swap-funded leveraged funds can hold cash
collateral exceeding NAV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

DIREXION_SYMBOLS = [
    "MUU", "MUD", "SOXL", "SOXS", "TMF", "TMV", "KORU", "TSLL", "TSLS",
    "NVDU", "NVDD", "AVL", "AMUU", "AMDD", "MSFU", "MSFD", "GGLL", "GGLS", "MRVU",
]
PROSHARES_TARGETS = {"TQQQ": 3.0, "SQQQ": -3.0, "UVXY": 1.5}
HEADERS = {"User-Agent": "marketzero-research/1.0"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def finite_float(value) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0.0


def parse_direxion(symbol: str, text: str) -> dict:
    lines = text.splitlines()
    shares = None
    header_index = None
    for index, line in enumerate(lines):
        if line.startswith("Shares Outstanding:"):
            try:
                shares = float(line.split(":", 1)[1].strip())
            except ValueError:
                shares = None
        if line.startswith('"TradeDate"'):
            header_index = index
            break
    if header_index is None:
        raise ValueError("missing Direxion TradeDate header")
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[header_index:]))))

    def value(row: dict) -> float:
        return finite_float(row.get("MarketValue"))

    def pct(row: dict) -> float:
        return finite_float(row.get("HoldingsPercent"))

    nonswap = [row for row in rows if "SWAP ASSET LEG" not in (row.get("SecurityDescription") or "")]
    swap = [row for row in rows if "SWAP ASSET LEG" in (row.get("SecurityDescription") or "")]
    equity = [row for row in nonswap if (row.get("StockTicker") or "").strip()]
    ratio_rows = [row for row in rows if abs(pct(row)) > 1e-9]
    denominator = sum(pct(row) ** 2 for row in ratio_rows)
    net = sum(pct(row) * value(row) for row in ratio_rows) / denominator * 100.0 if denominator else 0.0
    implied = [value(row) / (pct(row) / 100.0) for row in ratio_rows]
    signed_swap = sum(value(row) for row in swap)
    gross_swap = sum(abs(value(row)) for row in swap)
    direct_equity = sum(value(row) for row in equity)
    return {
        "symbol": symbol,
        "issuer": "direxion",
        "parser_version": "holdings_percent_net_assets_v2",
        "shares_outstanding": shares,
        "trade_dates": sorted({row.get("TradeDate") for row in rows if row.get("TradeDate")}),
        "net_assets_usd": net,
        "implied_net_assets_min_usd": min(implied) if implied else None,
        "implied_net_assets_max_usd": max(implied) if implied else None,
        "holdings_assets_sum_not_net_usd": sum(value(row) for row in nonswap),
        "direct_equity_usd": direct_equity,
        "signed_swap_notional_usd": signed_swap,
        "gross_swap_notional_usd": gross_swap,
        "signed_total_exposure_usd": direct_equity + signed_swap,
        "signed_total_exposure_ratio": (direct_equity + signed_swap) / net if net else None,
        "gross_swap_ratio": gross_swap / net if net else None,
        "direct_equity_ratio": direct_equity / net if net else None,
        "nav_per_share_est": net / shares if net and shares else None,
        "top_nonswap_positions": [
            {
                "description": row.get("SecurityDescription"),
                "ticker": row.get("StockTicker"),
                "market_value_usd": value(row),
                "pct_nav": pct(row),
            }
            for row in sorted(nonswap, key=value, reverse=True)[:8]
        ],
        "row_count": len(rows),
    }


def parse_proshares(symbol: str, text: str, target_leverage: float) -> dict:
    lines = text.splitlines()
    asof = None
    header_index = None
    for index, line in enumerate(lines):
        if line.startswith("AS OF "):
            asof = line.split(",", 1)[0].replace("AS OF ", "").strip()
        if line.startswith("Fund Ticker"):
            header_index = index
            break
    if header_index is None:
        raise ValueError("missing ProShares Fund Ticker header")
    raw = list(csv.DictReader(io.StringIO("\n".join(lines[header_index:]))))
    rows = []
    for item in raw:
        row = {(key.strip() if key else key): (value.strip() if isinstance(value, str) else value) for key, value in item.items() if key is not None}
        if row.get("Fund Ticker"):
            rows.append(row)

    def exposure(row: dict) -> float:
        return finite_float(row.get("Exposure Value (Notional + G/L)"))

    def market_value(row: dict) -> float:
        return finite_float(row.get("Market Value"))

    def description(row: dict) -> str:
        return (row.get("Security Description") or "").upper()

    def is_derivative(row: dict) -> bool:
        text = description(row)
        return "SWAP" in text or "FUTURE" in text or "E-MINI" in text

    def is_cashlike(row: dict) -> bool:
        text = description(row)
        return "PROSHARES GENIUS" in text or "MONEY MKT" in text or "MONEY MARKET" in text or "TREASURY" in text

    def is_net_other(row: dict) -> bool:
        return "NET OTHER ASSETS" in description(row)

    swaps = [row for row in rows if "SWAP" in description(row)]
    futures = [row for row in rows if "FUTURE" in description(row) or "E-MINI" in description(row)]
    direct = [row for row in rows if (row.get("Security Ticker") or "").strip() and not is_cashlike(row) and not is_net_other(row) and not is_derivative(row)]
    cashlike = [row for row in rows if is_cashlike(row) and not is_net_other(row)]

    def exposure_contribution(row: dict) -> float:
        if is_derivative(row):
            return exposure(row)
        if row in direct:
            return market_value(row)
        return 0.0

    signed = sum(exposure_contribution(row) for row in rows)
    gross = sum(abs(exposure_contribution(row)) for row in rows)
    net = sum(market_value(row) for row in rows)

    def brief(row: dict) -> dict:
        return {
            "description": row.get("Security Description"),
            "ticker": row.get("Security Ticker"),
            "exposure_usd": exposure(row),
            "market_value_usd": market_value(row),
        }

    return {
        "symbol": symbol,
        "issuer": "proshares",
        "as_of": asof,
        "target_leverage": target_leverage,
        "net_assets_usd": net,
        "signed_exposure_usd": signed,
        "gross_exposure_usd": gross,
        "signed_exposure_ratio": signed / net if net else None,
        "gross_exposure_ratio": gross / net if net else None,
        "target_leverage_validation_error_x": (signed / net - target_leverage) if net and target_leverage else None,
        "market_value_assets_sum_usd": net,
        "signed_swap_exposure_usd": sum(exposure(row) for row in swaps),
        "gross_swap_exposure_usd": sum(abs(exposure(row)) for row in swaps),
        "signed_futures_exposure_usd": sum(exposure(row) for row in futures),
        "direct_equity_market_value_usd": sum(market_value(row) for row in direct),
        "cashlike_market_value_usd": sum(market_value(row) for row in cashlike),
        "top_rows": [brief(row) for row in sorted(rows, key=lambda row: abs(exposure_contribution(row)) or abs(market_value(row)), reverse=True)[:10]],
        "row_count": len(rows),
    }


def fetch_text(session: requests.Session, url: str, timeout_secs: float) -> tuple[str, str]:
    response = session.get(url, headers=HEADERS, timeout=timeout_secs)
    response.raise_for_status()
    return response.text, hashlib.sha256(response.content).hexdigest()


def collect_snapshot(direxion_symbols: list[str], proshares_symbols: list[str], timeout_secs: float) -> dict:
    session = requests.Session()
    symbols: dict[str, dict] = {}
    for symbol in direxion_symbols:
        url = f"https://www.direxion.com/holdings/{symbol}.csv"
        try:
            text, digest = fetch_text(session, url, timeout_secs)
            if "TradeDate" not in text:
                raise ValueError("missing TradeDate")
            item = parse_direxion(symbol, text)
            item["url"] = url
            item["csv_sha256"] = digest
            symbols[symbol] = item
        except Exception as exc:  # per-symbol isolation: one issuer failure must not erase the rest
            symbols[symbol] = {"symbol": symbol, "issuer": "direxion", "url": url, "error": str(exc)}
    for symbol in proshares_symbols:
        target = PROSHARES_TARGETS.get(symbol)
        url = f"https://accounts.profunds.com/etfdata/ByFund/{symbol}-psdlyhld.csv"
        if target is None:
            symbols[symbol] = {"symbol": symbol, "issuer": "proshares", "url": url, "error": "missing_target_leverage_mapping"}
            continue
        try:
            text, digest = fetch_text(session, url, timeout_secs)
            if "Fund Ticker" not in text:
                raise ValueError("missing Fund Ticker")
            item = parse_proshares(symbol, text, target)
            item["url"] = url
            item["csv_sha256"] = digest
            symbols[symbol] = item
        except Exception as exc:
            symbols[symbol] = {"symbol": symbol, "issuer": "proshares", "url": url, "error": str(exc)}
    row = {
        "event_type": "leveraged_etf_official_holdings_snapshot",
        "research_only": True,
        "live_trading_authorized": False,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "symbols": symbols,
    }
    payload = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    row["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    return row


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direxion-symbols", nargs="+", default=DIREXION_SYMBOLS)
    parser.add_argument("--proshares-symbols", nargs="+", default=list(PROSHARES_TARGETS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-secs", type=float, default=15.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=600.0)
    args = parser.parse_args()
    failed = False
    while True:
        try:
            row = collect_snapshot([item.upper() for item in args.direxion_symbols], [item.upper() for item in args.proshares_symbols], float(args.timeout_secs))
            append_jsonl(args.out, row)
            errors = sum(1 for item in row["symbols"].values() if item.get("error"))
            print(json.dumps({"symbols": len(row["symbols"]), "errors": errors, "sha256": row["sha256"]}), flush=True)
        except Exception as exc:
            failed = True
            print(json.dumps({"error": str(exc)}), file=sys.stderr, flush=True)
        if not args.loop:
            return 1 if failed else 0
        time.sleep(float(args.interval_secs))


if __name__ == "__main__":
    sys.exit(main())
