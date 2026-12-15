"""Validate Binance/Hyperliquid cross-venue perpetual funding-spread carry.

Research-only diagnostic: both legs are perpetuals, so no spot notional is
required, but margin is fragmented across venues and price-oracle/basis risk
remains. Funding is reconstructed from public archives; no live-trading edge is
implied.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.binance_hl_carry_paper import BINANCE_HL_UNIVERSE
from scripts.validate_binance_samevenue_carry import LEVERAGED_OR_INVERSE_SYMBOLS, load_split_events


BINANCE_COST_BPS = 4.0
HL_COST_BPS = 4.5
FINANCING_ANNUAL_RATE = 0.035
SAFETY_MARGIN_ANNUAL = 0.01
HOLDING_HORIZON_DAYS = 90.0


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def binance_funding_hourly(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """Allocate each 8h Binance funding rate across the hours it settles."""
    out = pd.Series(np.nan, index=index, dtype=float)
    for _, row in events.iterrows():
        settlement = pd.Timestamp(row["time"]).floor("h")
        mask = (index <= settlement) & (index > settlement - pd.Timedelta(hours=8))
        out.loc[mask] = float(row["last_funding_rate"]) / 8.0
    return out


def load_crossvenue_pair(root: Path, base: str, coin: str) -> pd.DataFrame:
    safe = coin.lower().replace(":", "_")
    bspot = root / "binance_equity_futures" / f"{base.lower()}usdt_1h.csv"
    hp = root / "hyperliquid_candles" / f"{safe}_1h.csv"
    bf = root / "binance_equity_funding_reconstructed" / f"{base.lower()}usdt_funding_reconstructed.csv"
    hf = root / "hyperliquid_funding" / f"{safe}_funding.csv"

    binance = pd.read_csv(bspot, usecols=["open_time", "close"])
    binance["date"] = pd.to_datetime(pd.to_numeric(binance["open_time"]), unit="ms") + pd.Timedelta(hours=1)
    binance = binance.set_index("date")[["close"]].rename(columns={"close": "binance_close"})
    hl = pd.read_csv(hp, usecols=["t", "c"])
    hl["date"] = pd.to_datetime(pd.to_numeric(hl["t"]), unit="ms") + pd.Timedelta(hours=1)
    hl = hl.set_index("date")[["c"]].rename(columns={"c": "hl_close"})
    panel = binance.join(hl, how="inner").dropna()
    if len(panel) < 100:
        raise ValueError(f"insufficient overlapping candles for {base}")

    bevents = pd.read_csv(bf, usecols=["calc_time", "last_funding_rate"])
    bevents["time"] = pd.to_datetime(pd.to_numeric(bevents["calc_time"]), unit="ms").dt.floor("h")
    panel["binance_rate"] = binance_funding_hourly(bevents, panel.index)

    hl_funding = pd.read_csv(hf, usecols=["time", "funding_rate"])
    hl_funding["time"] = pd.to_datetime(hl_funding["time"]).dt.floor("h")
    panel["hl_rate"] = hl_funding.groupby("time")["funding_rate"].last().reindex(panel.index)
    return panel.dropna()


def simulate_spread_pair(
    panel: pd.DataFrame,
    *,
    binance_sign: float,
    hl_sign: float,
    leverage: float = 5.0,
    binance_cost_bps: float = BINANCE_COST_BPS,
    hl_cost_bps: float = HL_COST_BPS,
    financing_annual_rate: float = FINANCING_ANNUAL_RATE,
) -> dict:
    """Fixed-quantity cross-venue perp spread replay per unit initial notional.

    Signs are +1 for long and -1 for short. Positive funding costs longs and
    pays shorts. Cost is charged on both entry and exit legs. Financing is an
    opportunity cost on the sum of initial-margin capital isolated at the two
    venues; it is not exchange netting or a liquidation model.
    """
    if len(panel) < 3:
        return {}
    if binance_sign not in (-1.0, 1.0) or hl_sign not in (-1.0, 1.0):
        raise ValueError("perp signs must be +/-1")
    first = panel.iloc[0]
    qb = 1.0 / float(first["binance_close"])
    qh = 1.0 / float(first["hl_close"])
    db = panel["binance_close"].diff().fillna(0.0)
    dh = panel["hl_close"].diff().fillna(0.0)
    price = float(binance_sign) * qb * db + float(hl_sign) * qh * dh
    funding = -(
        float(binance_sign) * qb * panel["binance_close"] * panel["binance_rate"]
        + float(hl_sign) * qh * panel["hl_close"] * panel["hl_rate"]
    )
    margin_fraction = 2.0 / max(1.0, float(leverage))
    financing = pd.Series(
        -float(financing_annual_rate) * margin_fraction / (24.0 * 365.0),
        index=panel.index,
        dtype=float,
    )
    funding.iloc[0] = 0.0
    financing.iloc[0] = 0.0
    step = price + funding + financing
    entry_exit_one_way = (float(binance_cost_bps) + float(hl_cost_bps)) / 10_000.0
    step = step.copy()
    step.iloc[0] -= entry_exit_one_way
    step.iloc[-1] -= entry_exit_one_way
    equity = 1.0 + step.cumsum()
    std = float(step.std())
    days = max((panel.index[-1] - panel.index[0]).total_seconds() / 86400.0, 1e-9)
    return {
        "step": step,
        "total_return": float(equity.iloc[-1] - 1.0),
        "annualized_simple_return": float(step.sum() * 365.0 / days),
        "sharpe": float(step.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "max_drawdown": float((equity.cummax() - equity).max()),
        "price_pnl": float(price.sum()),
        "funding_pnl": float(funding.sum()),
        "financing_pnl": float(financing.sum()),
        "cost_pnl": float(-2.0 * entry_exit_one_way),
        "bars": int(len(panel)),
    }


def performance_only(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "step"}


def evaluate_window(panels: dict[str, pd.DataFrame], train_days: int, leverage: float = 5.0) -> dict:
    rows = []
    steps = {}
    common_start = min((panel.index.min() for panel in panels.values()), default=None)
    train_end = common_start + pd.Timedelta(days=int(train_days)) if common_start is not None else None
    for base, panel in panels.items():
        if train_end is None:
            continue
        train = panel[panel.index < train_end]
        test = panel[panel.index >= train_end]
        if len(train) < int(train_days * 24 * 0.9) or len(test) < 100:
            continue
        train_spread = float((train["hl_rate"] - train["binance_rate"]).mean() * 24.0 * 365.0)
        if train_spread >= 0.0:
            signs = {"binance_sign": 1.0, "hl_sign": -1.0}
            direction = "long_binance_short_hl"
        else:
            signs = {"binance_sign": -1.0, "hl_sign": 1.0}
            direction = "long_hl_short_binance"
        result = simulate_spread_pair(test, leverage=leverage, **signs)
        if not result:
            continue
        realized_spread = float((test["hl_rate"] - test["binance_rate"]).mean() * 24.0 * 365.0)
        row = {
            "base": base,
            "direction": direction,
            "train_spread_annual": train_spread,
            "abs_train_spread_annual": abs(train_spread),
            "realized_spread_annual": realized_spread,
            "directional_realized_spread_annual": float(np.sign(train_spread) * realized_spread),
            **performance_only(result),
        }
        rows.append(row)
        steps[base] = result["step"]
    rows.sort(key=lambda x: x["abs_train_spread_annual"], reverse=True)
    ranked = [row["base"] for row in rows]
    portfolios = {}
    for n in [1, 3, 5]:
        selected = ranked[:n]
        if not selected:
            continue
        aligned = pd.concat([steps[base] for base in selected], axis=1, join="inner")
        if not len(aligned):
            continue
        step = aligned.mean(axis=1)
        equity = 1.0 + step.cumsum()
        std = float(step.std())
        days = max((step.index[-1] - step.index[0]).total_seconds() / 86400.0, 1e-9)
        portfolios[f"top{n}_absolute_train_spread"] = {
            "selected": selected,
            "total_return": float(equity.iloc[-1] - 1.0),
            "annualized_simple_return": float(step.sum() * 365.0 / days),
            "sharpe": float(step.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
            "max_drawdown": float((equity.cummax() - equity).max()),
            "bars": int(len(step)),
        }
    pred = pd.Series([row["train_spread_annual"] for row in rows], dtype=float)
    realized = pd.Series([row["realized_spread_annual"] for row in rows], dtype=float)
    directional = pd.Series([row["directional_realized_spread_annual"] for row in rows], dtype=float)
    summary = {
        "pair_count": len(rows),
        "positive_total_return_pairs": int(sum(row["total_return"] > 0.0 for row in rows)),
        "train_realized_spread_correlation": float(pred.corr(realized)) if len(rows) > 2 else None,
        "mean_directional_realized_spread_annual": float(directional.mean()) if len(directional) else 0.0,
    }
    roundtrip_cost_annual = 2.0 * (BINANCE_COST_BPS + HL_COST_BPS) / 10_000.0 * 365.0 / HOLDING_HORIZON_DAYS
    required_annual = (
        FINANCING_ANNUAL_RATE * (2.0 / float(leverage))
        + roundtrip_cost_annual
        + SAFETY_MARGIN_ANNUAL
    )
    return {
        "train_days": int(train_days),
        "leverage": float(leverage),
        "required_carry_hurdle_annual": float(required_annual),
        "summary": summary,
        "pairs": rows,
        "portfolios": portfolios,
    }


def run_validation(root: Path) -> dict:
    panels = {}
    errors = {}
    for base, coin in BINANCE_HL_UNIVERSE.items():
        try:
            panels[base] = load_crossvenue_pair(root, base, coin)
        except Exception as exc:  # noqa: BLE001 - report per-pair coverage failure
            errors[base] = str(exc)[:200]
    split_events = load_split_events(root / "binance_corporate_actions_forward.jsonl")
    excluded = sorted(set(split_events) | set(LEVERAGED_OR_INVERSE_SYMBOLS))
    evaluation_panels = {base: panel for base, panel in panels.items() if base not in excluded}
    windows = {str(days): evaluate_window(evaluation_panels, days, leverage=5.0) for days in [7, 14, 21, 30]}
    leverage_sensitivity = {
        str(leverage): evaluate_window(evaluation_panels, 30, leverage=float(leverage)).get("portfolios", {})
        for leverage in [3, 5, 10]
    }
    return {
        "caveat": "research-only delayed-archive validation; Binance funding after the public funding archive is reconstructed, margin transfer/liquidation/corporate-action risk is not simulated, and funding-spread nowcasts are not executable until current exchange data access exists",
        "pairs_loaded": sorted(panels),
        "excluded_pairs": {
            "split_or_rebase_events": sorted(set(split_events) & set(panels)),
            "leveraged_or_inverse": sorted(set(LEVERAGED_OR_INVERSE_SYMBOLS) & set(panels)),
        },
        "evaluation_pairs": sorted(evaluation_panels),
        "errors": errors,
        "cost_model": "4bps Binance perp taker + 4.5bps Hyperliquid taker per entry/exit leg, fixed-quantity replay, opportunity cost on isolated initial margin only",
        "windows": windows,
        "leverage_sensitivity_train30": leverage_sensitivity,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_hl_crossvenue_spread_validation.json")
    args = ap.parse_args()
    result = run_validation(Path(args.artifact_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False))
    summary = {}
    for name, window in result["windows"].items():
        summary[name] = {
            key: {
                "total_pct": round(v["total_return"] * 100.0, 3),
                "ann_pct": round(v["annualized_simple_return"] * 100.0, 2),
                "sharpe": round(v["sharpe"], 2),
                "selected": v["selected"],
            }
            for key, v in window["portfolios"].items()
        }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
