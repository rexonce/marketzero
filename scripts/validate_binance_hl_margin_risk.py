"""Cross-venue basis-shock and liquidation-buffer diagnostics for the paper basket."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.binance_hl_carry_paper import BINANCE_HL_UNIVERSE, load_decisions
from scripts.validate_binance_funding_forecast import json_safe


def load_basis_panel(cache: Path, base: str) -> pd.Series:
    coin = BINANCE_HL_UNIVERSE[base]
    safe = coin.lower().replace(":", "_")
    spot = pd.read_csv(cache / "binance" / f"{base.lower()}_binance_1h.csv")
    spot["date"] = pd.to_datetime(pd.to_numeric(spot["open_time"]), unit="ms")
    spot = spot.set_index("date")
    perp = pd.read_csv(cache / "hl_candles" / f"{safe}_1h.csv")
    perp["date"] = pd.to_datetime(pd.to_numeric(perp["t"]), unit="ms")
    perp = perp.set_index("date")
    pair = spot[["close"]].join(perp[["c"]], how="inner").dropna()
    if pair.empty:
        raise ValueError(f"no overlapping spot/perp candles for {base}")
    return np.log(pair["close"] / pair["c"])


def margin_risk_rows(decisions: list[dict], cache: Path) -> list[dict]:
    if not decisions:
        return []
    latest = sorted(decisions, key=lambda x: pd.Timestamp(x["decision_boundary"]))[-1]
    rows = []
    for base, weight in sorted((latest.get("weights") or {}).items()):
        if not weight:
            continue
        meta = (latest.get("funding_forecasts") or {}).get(base) or {}
        max_leverage = float(meta.get("max_leverage") or 1.0)
        initial_margin_rate = 1.0 / max_leverage
        maintenance_margin_rate = initial_margin_rate / 2.0
        isolated_buffer = initial_margin_rate - maintenance_margin_rate
        try:
            basis = load_basis_panel(cache, base)
            adverse_1h = -basis.diff().dropna()
            adverse_24h = -basis.diff(24).dropna()
            row = {
                "symbol": base,
                "weight": float(weight),
                "max_leverage": max_leverage,
                "only_isolated": meta.get("only_isolated"),
                "margin_mode": meta.get("margin_mode"),
                "initial_margin_rate": initial_margin_rate,
                "estimated_maintenance_margin_rate": maintenance_margin_rate,
                "isolated_liquidation_buffer_fraction": isolated_buffer,
                "basis_observations": int(len(basis)),
                "basis_last_fraction": float(np.exp(basis.iloc[-1]) - 1.0),
                "max_adverse_basis_move_1h": float(adverse_1h.max()),
                "p99_adverse_basis_move_1h": float(adverse_1h.quantile(0.99)),
                "max_adverse_basis_move_24h": float(adverse_24h.max()),
                "p99_adverse_basis_move_24h": float(adverse_24h.quantile(0.99)),
                "historical_max_24h_over_isolated_buffer": float(adverse_24h.max() / isolated_buffer) if isolated_buffer > 0 else None,
                "leverage_scenarios": {
                    str(int(leverage)): {
                        "initial_margin_rate": 1.0 / float(leverage),
                        "liquidation_buffer_fraction": 1.0 / float(leverage) - maintenance_margin_rate,
                        "max24h_adverse_over_buffer": float(adverse_24h.max() / (1.0 / float(leverage) - maintenance_margin_rate)),
                    }
                    for leverage in sorted({int(max_leverage), 10, 5, 3, 2})
                    if leverage <= max_leverage and (1.0 / float(leverage) - maintenance_margin_rate) > 0.0
                },
            }
        except Exception as exc:
            row = {"symbol": base, "weight": float(weight), "error": str(exc)}
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default="artifacts/binance_hl_carry_paper/binance_hl_carry_decisions.jsonl")
    ap.add_argument("--cache", default="artifacts/binance_hl_carry_paper/cache")
    ap.add_argument("--out", default="artifacts/research_loop/binance_hl_margin_risk.json")
    args = ap.parse_args()
    rows = margin_risk_rows(load_decisions(Path(args.decisions)), Path(args.cache))
    worst = max((x.get("historical_max_24h_over_isolated_buffer") or 0.0 for x in rows), default=0.0)
    result = json_safe({
        "caveat": "short-sample basis diagnostic, not a liquidation simulator; excludes margin tiers, oracle/mark discontinuities, corporate-action halts, fees, funding credits, cross-margin offsets, and the fact that off-venue bStock collateral cannot automatically support Hyperliquid margin",
        "rows": rows,
        "worst_historical_max24h_over_isolated_buffer": worst,
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
