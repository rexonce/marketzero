"""Discover current Binance bStock spot / RWA perpetual carry-pair candidates."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

SPOT_EXCHANGE_INFO = "https://data-api.binance.vision/api/v3/exchangeInfo"
COINGECKO_BINANCE_FUTURES = "https://api.coingecko.com/api/v3/derivatives/exchanges/binance_futures"


def discover_carry_universe(timeout: float = 20.0) -> dict:
    spot_response = requests.get(SPOT_EXCHANGE_INFO, timeout=timeout)
    spot_response.raise_for_status()
    spot_rows = spot_response.json().get("symbols", [])
    bstocks = sorted(
        str(x["symbol"])[:-5].upper()
        for x in spot_rows
        if str(x.get("symbol", "")).endswith("BUSDT") and x.get("status") == "TRADING"
    )
    perp_response = requests.get(
        COINGECKO_BINANCE_FUTURES, params={"include_tickers": "all"}, timeout=timeout
    )
    perp_response.raise_for_status()
    perp_rows = perp_response.json().get("tickers", [])
    rwa_perps = sorted({
        str(x["base"]).upper()
        for x in perp_rows
        if x.get("rwa_id") and x.get("contract_type") == "perpetual" and x.get("base")
    })
    overlap = sorted(set(bstocks) & set(rwa_perps))
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": "Binance public spot exchangeInfo plus CoinGecko public derivatives tape",
        "bstock_count": len(bstocks),
        "rwa_perpetual_count": len(rwa_perps),
        "overlap_count": len(overlap),
        "overlap_symbols": overlap,
        "bstock_without_matching_rwa_perp": sorted(set(bstocks) - set(rwa_perps)),
        "rwa_perp_without_matching_bstock": sorted(set(rwa_perps) - set(bstocks)),
        "caveat": "ticker overlap is only a candidate list; product type, corporate actions, jurisdiction, listing age, liquidity, leveraged/inverse exposure, and exact oracle/bstock reference must be validated separately",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/binance_carry_universe.json")
    args = ap.parse_args()
    result = discover_carry_universe()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ["bstock_count", "rwa_perpetual_count", "overlap_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
