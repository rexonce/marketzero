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


def _close_time_index(times: pd.Series) -> pd.Series:
    return pd.to_datetime(pd.to_numeric(times), unit="ms") + pd.Timedelta(hours=1)


def load_crossvenue_pair(root: Path, base: str, coin: str) -> pd.DataFrame:
    """Load a continuous hourly close-time panel with event-based funding rates.

    Each venue is forward-filled independently only for mark-to-market continuity.
    Observation/coverage flags are retained so entry-time and training eligibility
    can be enforced causally instead of dropping a pair because of future gaps.
    """
    safe = coin.lower().replace(":", "_")
    bspot = root / "binance_equity_futures" / f"{base.lower()}usdt_1h.csv"
    hp = root / "hyperliquid_candles" / f"{safe}_1h.csv"
    bf = root / "binance_equity_funding_reconstructed" / f"{base.lower()}usdt_funding_reconstructed.csv"
    hf = root / "hyperliquid_funding" / f"{safe}_funding.csv"

    binance = pd.read_csv(bspot, usecols=["open_time", "close"])
    binance["date"] = _close_time_index(binance["open_time"])
    bclose = binance.set_index("date")["close"].astype(float).sort_index()
    hl = pd.read_csv(hp, usecols=["t", "c"])
    hl["date"] = _close_time_index(hl["t"])
    hclose = hl.set_index("date")["c"].astype(float).sort_index()
    if bclose.empty or hclose.empty:
        raise ValueError(f"insufficient overlapping candles for {base}")

    start = max(bclose.index.min(), hclose.index.min())
    end = min(bclose.index.max(), hclose.index.max())
    index = pd.date_range(start, end, freq="h")
    if len(index) < 100:
        raise ValueError(f"insufficient continuous panel for {base}")
    panel = pd.DataFrame(index=index)
    panel["binance_close"] = bclose.reindex(index, method="ffill")
    panel["hl_close"] = hclose.reindex(index, method="ffill")
    panel["binance_observed"] = index.isin(set(bclose.index)).astype(int)
    panel["hl_observed"] = index.isin(set(hclose.index)).astype(int)
    panel["price_forward_filled"] = ((panel["binance_observed"] == 0) | (panel["hl_observed"] == 0)).astype(int)
    if panel[["binance_close", "hl_close"]].isna().any().any():
        raise ValueError(f"cannot construct entry marks for {base}")

    hl_funding = pd.read_csv(hf, usecols=["time", "funding_rate"])
    hl_funding["time"] = pd.to_datetime(hl_funding["time"]).dt.floor("h")
    hl_events = hl_funding.groupby("time")["funding_rate"].last().reindex(index)
    panel["hl_event_rate"] = hl_events.fillna(0.0).astype(float)
    panel["hl_funding_observed"] = hl_events.notna().astype(int)

    bevents = pd.read_csv(bf, usecols=["calc_time", "last_funding_rate"])
    bevents["time"] = pd.to_datetime(pd.to_numeric(bevents["calc_time"]), unit="ms").dt.floor("h")
    binance_events = bevents.groupby("time")["last_funding_rate"].last().reindex(index)
    panel["binance_event_rate"] = binance_events.fillna(0.0).astype(float)
    # Binance equity-perp settlements in this sample occur at 00/08/16 UTC.
    panel["binance_funding_expected"] = index.hour.isin([0, 8, 16]).astype(int)
    panel["binance_funding_observed"] = binance_events.notna().astype(int)
    return panel


def funding_coverage_missing(panel: pd.DataFrame) -> pd.Series:
    """True where a settlement required for replay is absent from public archives."""
    index = panel.index
    if "hl_funding_observed" in panel:
        hl_missing = panel["hl_funding_observed"].astype(int) == 0
    else:
        hl_missing = pd.Series(False, index=index)
    if "binance_funding_expected" in panel:
        expected = panel["binance_funding_expected"].astype(int) == 1
    else:
        expected = pd.Series(index.hour.isin([0, 8, 16]), index=index)
    if "binance_funding_observed" in panel:
        binance_missing = expected & (panel["binance_funding_observed"].astype(int) == 0)
    else:
        binance_missing = pd.Series(False, index=index)
    return hl_missing | binance_missing


def causal_training_spread_annual(panel: pd.DataFrame, train_end: pd.Timestamp) -> float:
    """Mean realized HL-minus-Binance funding spread strictly before entry."""
    train = panel[panel.index < pd.Timestamp(train_end)]
    if not len(train) or bool(funding_coverage_missing(train).any()):
        return float("nan")
    return float((train["hl_event_rate"].sum() - train["binance_event_rate"].sum()) / len(train) * 24.0 * 365.0)


def simulate_spread_pair(
    panel: pd.DataFrame,
    *,
    binance_sign: float,
    hl_sign: float,
    leverage: float = 5.0,
    binance_cost_bps: float = BINANCE_COST_BPS,
    hl_cost_bps: float = HL_COST_BPS,
    financing_annual_rate: float = FINANCING_ANNUAL_RATE,
    forced_exit_before: pd.Timestamp | None = None,
) -> dict:
    """Fixed-quantity cross-venue perp spread replay per unit initial notional.

    The position is opened after the first close, so funding settling at that
    boundary is not booked. If public funding coverage or a corporate-action
    adjustment makes continuation impossible, the position is conservatively
    closed at the last complete pre-censor bar and the remaining calendar is
    held as cash. This is a measurement/corporate-action approximation, not a
    liquidation or margin-transfer model.
    """
    if len(panel) < 2:
        return {}
    if binance_sign not in (-1.0, 1.0) or hl_sign not in (-1.0, 1.0):
        raise ValueError("perp signs must be +/-1")

    censor_times = []
    missing = funding_coverage_missing(panel).copy()
    # A settlement exactly at the entry close belongs to the prior holder and is
    # deliberately not booked, so missing archive coverage for that timestamp is
    # irrelevant to this replay.
    missing.iloc[0] = False
    if bool(missing.any()):
        censor_times.append(pd.Timestamp(missing[missing].index[0]))
        censor_reason = "missing_public_funding_coverage"
    else:
        censor_reason = None
    if forced_exit_before is not None:
        censor_times.append(pd.Timestamp(forced_exit_before))
    censor_time = min(censor_times) if censor_times else None
    active = panel if censor_time is None else panel[panel.index < censor_time]
    if not len(active):
        return {}
    observed = pd.Series(True, index=active.index)
    if "binance_observed" in active:
        observed &= active["binance_observed"].astype(int) == 1
    if "hl_observed" in active:
        observed &= active["hl_observed"].astype(int) == 1
    if not bool(observed.iloc[-1]):
        valid_exit_times = observed[observed].index
        if not len(valid_exit_times):
            return {}
        active = active.loc[:valid_exit_times[-1]]

    first = active.iloc[0]
    last = active.iloc[-1]
    qb = 1.0 / float(first["binance_close"])
    qh = 1.0 / float(first["hl_close"])
    db = active["binance_close"].diff().fillna(0.0)
    dh = active["hl_close"].diff().fillna(0.0)
    price_active = float(binance_sign) * qb * db + float(hl_sign) * qh * dh
    funding_active = -(
        float(binance_sign) * qb * active["binance_close"] * active["binance_event_rate"]
        + float(hl_sign) * qh * active["hl_close"] * active["hl_event_rate"]
    )
    funding_active = funding_active.copy()
    funding_active.iloc[0] = 0.0
    elapsed_active = active.index.to_series().diff().dt.total_seconds().fillna(0.0) / 3600.0
    margin_fraction = 2.0 / max(1.0, float(leverage))
    financing_active = -float(financing_annual_rate) * margin_fraction * elapsed_active / (24.0 * 365.0)

    entry_cost = (float(binance_cost_bps) + float(hl_cost_bps)) / 10_000.0
    exit_cost = (
        float(binance_cost_bps) * qb * float(last["binance_close"])
        + float(hl_cost_bps) * qh * float(last["hl_close"])
    ) / 10_000.0
    step_active = (price_active + funding_active + financing_active).copy()
    step_active.iloc[0] -= entry_cost
    step_active.iloc[-1] -= exit_cost

    step = pd.Series(0.0, index=panel.index, dtype=float)
    step.loc[step_active.index] = step_active
    equity = 1.0 + step.cumsum()
    peak = equity.cummax().clip(lower=1.0)
    std = float(step.std())
    days = max((panel.index[-1] - panel.index[0]).total_seconds() / 86400.0, 1e-9)
    return {
        "step": step,
        "total_return": float(equity.iloc[-1] - 1.0),
        "annualized_simple_return": float(step.sum() * 365.0 / days),
        "sharpe": float(step.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
        "max_drawdown": float((peak - equity).max()),
        "price_pnl": float(price_active.sum()),
        "funding_pnl": float(funding_active.sum()),
        "financing_pnl": float(financing_active.sum()),
        "cost_pnl": float(-entry_cost - exit_cost),
        "forward_filled_hours": int(panel.get("price_forward_filled", pd.Series(0, index=panel.index)).sum()),
        "bars": int(len(panel)),
        "active_bars": int(len(active)),
        "exit_time": active.index[-1],
        "censored": bool(censor_time is not None),
        "censor_time": censor_time,
        "censor_reason": censor_reason if censor_time is not None else None,
    }


def performance_only(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "step"}


def evaluate_window(
    panels: dict[str, pd.DataFrame],
    train_days: int,
    leverage: float = 5.0,
    corporate_actions: dict[str, list[dict]] | None = None,
) -> dict:
    rows = []
    steps = {}
    common_start = min((panel.index.min() for panel in panels.values()), default=None)
    train_end = common_start + pd.Timedelta(days=int(train_days)) if common_start is not None else None

    # Eligibility is causal: enough pre-entry calendar/training funding coverage.
    # Ineligible late listings do not determine the measurement end for eligible
    # pairs, and post-entry archive gaps never change the ranking.
    eligible: dict[str, tuple[pd.DataFrame, float]] = {}
    if train_end is not None:
        for base, panel in panels.items():
            train = panel[panel.index < train_end]
            if len(train) < int(train_days * 24 * 0.9):
                continue
            train_spread = causal_training_spread_annual(panel, train_end)
            if np.isfinite(train_spread):
                eligible[base] = (panel, train_spread)
    common_end = min((panel.index.max() for panel, _ in eligible.values()), default=None)

    for base, (panel, train_spread) in eligible.items():
        if train_end is None or common_end is None or train_end >= common_end:
            continue
        test = panel[(panel.index >= train_end) & (panel.index <= common_end)]
        if len(test) < 2:
            continue
        if train_spread >= 0.0:
            signs = {"binance_sign": 1.0, "hl_sign": -1.0}
            direction = "long_binance_short_hl"
        else:
            signs = {"binance_sign": -1.0, "hl_sign": 1.0}
            direction = "long_hl_short_binance"

        first = test.iloc[0]
        entry_observed = bool(int(first.get("binance_observed", 1)) and int(first.get("hl_observed", 1)))
        forced_exit = None
        for event in (corporate_actions or {}).get(base, []):
            boundary = event.get("adjustment_boundary")
            if boundary:
                ts = pd.Timestamp(boundary)
                if ts > train_end and (forced_exit is None or ts < forced_exit):
                    forced_exit = ts
        result = simulate_spread_pair(test, leverage=leverage, forced_exit_before=forced_exit, **signs) if entry_observed else {}
        if not result:
            rows.append({
                "base": base,
                "direction": direction,
                "train_spread_annual": train_spread,
                "abs_train_spread_annual": abs(train_spread),
                "error": "no observed entry price on both venues" if not entry_observed else "insufficient post-entry archive coverage for replay",
            })
            continue
        active_test = test.loc[:result["exit_time"]]
        # The entry boundary settlement belongs to the prior holder, so realized
        # spread is measured only after the position is open.
        active_after_entry = active_test.iloc[1:]
        realized = active_after_entry["hl_event_rate"].sum() - active_after_entry["binance_event_rate"].sum()
        realized_hours = len(active_after_entry)
        realized_spread = float(realized / realized_hours * 24.0 * 365.0) if realized_hours else float("nan")
        row = {
            "base": base,
            "direction": direction,
            "train_spread_annual": train_spread,
            "abs_train_spread_annual": abs(train_spread),
            "realized_spread_annual": realized_spread,
            "directional_realized_spread_annual": float(np.sign(train_spread) * realized_spread),
            "forced_corporate_action_exit": forced_exit.isoformat() if forced_exit is not None else None,
            **performance_only(result),
        }
        rows.append(row)
        steps[base] = result["step"]
    rows.sort(key=lambda x: x["abs_train_spread_annual"], reverse=True)
    ranked = [row["base"] for row in rows]
    portfolios = {}
    for n in [1, 3, 5]:
        selected = ranked[:n]
        if not selected or any(base not in steps for base in selected):
            continue
        aligned = pd.concat([steps[base] for base in selected], axis=1, join="inner")
        if not len(aligned):
            continue
        step = aligned.mean(axis=1)
        equity = 1.0 + step.cumsum()
        peak = equity.cummax().clip(lower=1.0)
        std = float(step.std())
        days = max((step.index[-1] - step.index[0]).total_seconds() / 86400.0, 1e-9)
        portfolios[f"top{n}_absolute_train_spread"] = {
            "selected": selected,
            "total_return": float(equity.iloc[-1] - 1.0),
            "annualized_simple_return": float(step.sum() * 365.0 / days),
            "sharpe": float(step.mean() / std * np.sqrt(24.0 * 365.0)) if std > 1e-12 else 0.0,
            "max_drawdown": float((peak - equity).max()),
            "bars": int(len(step)),
        }
    valid_rows = [row for row in rows if "error" not in row]
    stats_rows = [
        row for row in valid_rows
        if np.isfinite(float(row.get("realized_spread_annual", float("nan"))))
    ]
    pred = pd.Series([row["train_spread_annual"] for row in stats_rows], dtype=float)
    realized = pd.Series([row["realized_spread_annual"] for row in stats_rows], dtype=float)
    directional = pd.Series([row["directional_realized_spread_annual"] for row in stats_rows], dtype=float)
    summary = {
        "pair_count": len(valid_rows),
        "measured_spread_pair_count": len(stats_rows),
        "positive_total_return_pairs": int(sum(row["total_return"] > 0.0 for row in valid_rows)),
        "train_realized_spread_correlation": float(pred.corr(realized)) if len(stats_rows) > 2 else None,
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
        "common_start": common_start,
        "train_end": train_end,
        "common_end": common_end,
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
    # Leveraged/inverse products are excluded because that product type is knowable
    # ex ante. Split/rebase events are not used to filter the ranking; positions in
    # affected names are conservatively forced to cash before the adjustment.
    evaluation_panels = {base: panel for base, panel in panels.items() if base not in set(LEVERAGED_OR_INVERSE_SYMBOLS)}
    windows = {
        str(days): evaluate_window(evaluation_panels, days, leverage=5.0, corporate_actions=split_events)
        for days in [7, 14, 21, 30]
    }
    leverage_sensitivity = {
        str(leverage): evaluate_window(
            evaluation_panels, 30, leverage=float(leverage), corporate_actions=split_events
        ).get("portfolios", {})
        for leverage in [3, 5, 10]
    }
    return {
        "caveat": "research-only delayed-archive validation; Binance funding after the public funding archive is reconstructed, sporadic missing price hours are forward-filled only as marks, margin transfer/liquidation risk is not simulated, split/rebase positions are forced to cash before adjustment as a conservative approximation, and funding-spread nowcasts are not executable until current exchange data access exists",
        "pairs_loaded": sorted(panels),
        "excluded_pairs": {
            "leveraged_or_inverse": sorted(set(LEVERAGED_OR_INVERSE_SYMBOLS) & set(panels)),
        },
        "corporate_action_pairs": sorted(set(split_events) & set(panels)),
        "evaluation_pairs": sorted(evaluation_panels),
        "errors": errors,
        "cost_model": "4bps Binance perp taker + 4.5bps Hyperliquid taker on actual entry/exit notionals, fixed-quantity replay, exact settlement-time funding, elapsed-hour opportunity cost on isolated initial margin only",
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
