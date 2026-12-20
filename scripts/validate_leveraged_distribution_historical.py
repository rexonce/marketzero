"""Close-price historical sanity replay for September leveraged-ETF distributions.

This is a coarse structural diagnostic, not executable proof: it uses hourly closes,
excludes funding/liquidity/adverse selection, and skips any branch whose spot and
perpetual candles cannot be synchronized exactly.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import pandas as pd

EVENTS = {
    "SOXL": {"amount": 0.09290, "announce": "2026-09-21 21:11", "ref": "2026-09-22 00:00"},
    "SOXS": {"amount": 0.43641, "announce": "2026-09-21 06:00", "ref": "2026-09-22 00:00"},
    "MUU": {"amount": 0.20279, "announce": "2026-09-21 06:00", "ref": "2026-09-22 00:00"},
    "TQQQ": {"amount": 0.156012, "announce": "2026-09-21 06:00", "ref": "2026-09-23 00:00"},
    "SQQQ": {"amount": 0.473413, "announce": "2026-09-21 06:00", "ref": "2026-09-23 00:00"},
}
EXIT_HOURS = [2, 6, 24, 48]
BASE_FEE_BP = 28.0


def utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def load(symbol: str, artifact_root: Path):
    spot_path = artifact_root / "binance_bstock_candles" / f"{symbol.lower()}busdt_1h.csv"
    perp_path = artifact_root / "binance_equity_futures" / f"{symbol.lower()}usdt_1h.csv"
    spot = pd.read_csv(spot_path)
    perp = pd.read_csv(perp_path)
    for frame in (spot, perp):
        frame["ts"] = pd.to_datetime(frame.open_time, unit="ms", utc=True) + pd.Timedelta(hours=1)
    return spot.set_index("ts").sort_index(), perp.set_index("ts").sort_index()


def paired_close_at_or_after(spot, perp, target, maxhours: int = 2):
    """First exact shared close timestamp at/after target, or None.

    Hourly candles can be missing independently in the two markets. Pairing one
    market's later close with the other's earlier close would create a false
    unhedged interval, so mismatched timestamps are skipped rather than repaired.
    """
    target = utc_timestamp(target)
    end = target + pd.Timedelta(hours=maxhours)
    spot_times = spot.index[(spot.index >= target) & (spot.index <= end)]
    for ts in spot_times:
        if ts in perp.index:
            return {
                "ts": ts,
                "spot": float(spot.loc[ts].close),
                "perp": float(perp.loc[ts].close),
            }
    return None


def replay_events(artifact_root: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    skipped = []
    for symbol, event in EVENTS.items():
        spot, perp = load(symbol, artifact_root)
        reference = utc_timestamp(event["ref"])
        announcement = utc_timestamp(event["announce"])
        entries = {
            "ann_plus_1h": announcement + pd.Timedelta(hours=1),
            "ref_minus_2h": reference - pd.Timedelta(hours=2),
            "ref_minus_1h": reference - pd.Timedelta(hours=1),
        }
        for entry_name, entry_target in entries.items():
            entry = paired_close_at_or_after(spot, perp, entry_target)
            if entry is None:
                skipped.append({"symbol": symbol, "entry": entry_name, "reason": "missing_synchronized_entry_close"})
                continue
            if entry["ts"] >= reference:
                skipped.append({"symbol": symbol, "entry": entry_name, "reason": "entry_not_before_snapshot"})
                continue
            for exit_hours in EXIT_HOURS:
                exit_target = reference + pd.Timedelta(hours=exit_hours)
                exit_pair = paired_close_at_or_after(spot, perp, exit_target)
                if exit_pair is None:
                    skipped.append({"symbol": symbol, "entry": entry_name, "exit_h": exit_hours, "reason": "missing_synchronized_exit_close"})
                    continue
                notional = 1000.0
                spot_units = notional / entry["spot"]
                perp_units = notional / entry["perp"]
                spot_pnl = spot_units * (exit_pair["spot"] - entry["spot"])
                perp_pnl = perp_units * (entry["perp"] - exit_pair["perp"])
                credit70 = spot_units * event["amount"] * 0.7
                credit_gross = spot_units * event["amount"]
                pricebp = (spot_pnl + perp_pnl) / notional * 10_000.0
                total70 = (spot_pnl + perp_pnl + credit70) / notional * 10_000.0
                total_gross = (spot_pnl + perp_pnl + credit_gross) / notional * 10_000.0
                rows.append({
                    "symbol": symbol,
                    "entry": entry_name,
                    "exit_h": exit_hours,
                    "entry_close_utc": entry["ts"].isoformat(),
                    "exit_close_utc": exit_pair["ts"].isoformat(),
                    "pricebp": round(pricebp, 1),
                    "net70bp": round(total70, 1),
                    "net70_after28bp": round(total70 - BASE_FEE_BP, 1),
                    "grossbp": round(total_gross, 1),
                })
    return rows, skipped


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    rows, skipped = replay_events(args.artifact_root)
    print("symbol entry exit pricebp net70bp after28bp grossbp")
    for row in rows:
        print(row["symbol"], row["entry"], row["exit_h"], row["pricebp"], row["net70bp"], row["net70_after28bp"], row["grossbp"])
    print("summary after28 net70 mean/median/positive")
    for entry_name in ("ann_plus_1h", "ref_minus_2h", "ref_minus_1h"):
        values = [row["net70_after28bp"] for row in rows if row["entry"] == entry_name]
        if not values:
            print(entry_name, 0, "no synchronized samples")
            continue
        print(entry_name, len(values), round(statistics.mean(values), 1), round(statistics.median(values), 1), sum(x > 0 for x in values), "/", len(values))
    if skipped:
        print("skipped", len(skipped), "branches without synchronized eligible candles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
