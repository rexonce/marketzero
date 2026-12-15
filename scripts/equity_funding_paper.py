"""Forward paper tracker for liquid OKX equity/commodity-perpetual funding carry.

Research-only falsification experiment. Historical evidence is short-sample,
artifact-sensitive, and below promotion standards; this tracker exists to create
prospective immutable evidence, not to authorize live trading.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.config import Config
from marketzero.ml_alpha import _masked_z, hysteresis_quantile_weights
from scripts.crypto_paper import (
    _data_is_fresh,
    _load_decisions,
    _pinned_universe_symbols,
)
from scripts.crowding_paper import (
    causal_trailing_quote_volume_mask,
    load_okx_universe_with_quote_volume,
)
from scripts.funding_carry_paper import (
    apply_rebalance_band,
    capture_liquidity_snapshot,
    estimate_execution_costs,
    replay_carry,
    stored_weight_vector,
)

# Fixed ex ante for the forward experiment. The list excludes leveraged/inverse
# products and symbols already found to have extreme corporate-action/data-reset
# prints during historical review. It is broader than the currently liquid set;
# the causal trailing quote-volume mask below determines actual eligibility.
EQUITY_CARRY_UNIVERSE = [
    "XAUUSDT", "NVDAUSDT", "MUUSDT", "SKHYNIXUSDT", "XAGUSDT",
    "QQQUSDT", "SKHYUSDT", "CLUSDT", "MSTRUSDT", "GOOGLUSDT",
    "TSLAUSDT", "EWYUSDT", "BZUSDT", "CRCLUSDT", "NGUSDT",
    "INTCUSDT", "MINIMAXUSDT", "AMDUSDT", "AAPLUSDT", "DRAMUSDT",
    "ZHIPUUSDT", "SAMSUNGUSDT", "ZHONGJIUSDT", "SPYUSDT", "NBISUSDT",
    "MRVLUSDT", "AVGOUSDT", "CRWVUSDT", "UNITREEUSDT", "ORCLUSDT",
]

FROZEN_EQUITY_CARRY_CONFIG = {
    "entry_quantile": 0.25,
    "exit_quantile": 0.45,
    "rebalance_every": 24,
    "lookback_bars": 18,
    "min_trailing_quote_volume": 10_000_000.0,
    "liquidity_lookback_days": 30,
    "paper_equity_usdt": 100000.0,
    "validation_note": "forward-adjusted prices correct split/rebase returns, but funding history is short and the pilot remains far below promotion evidence",
}


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "equity_funding_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "equity_funding_status.json"


def funding_coverage_mask(universe, funding_frames: list[pd.DataFrame]) -> np.ndarray:
    """True only after a symbol's first locally observed realized funding event.

    Before the public-history boundary, zeros are missing data rather than real
    zero funding. After the first event, zero entries mean no settlement inside
    that containing candle and are valid inputs to the rolling causal mean.
    """
    out = np.zeros((universe.n_bars, universe.n_assets), dtype=bool)
    close_times = universe.dates + pd.Timedelta(hours=4)
    close_values = close_times.to_numpy(dtype="datetime64[ns]")
    for j, df in enumerate(funding_frames):
        if df is None or not len(df) or "calc_time" not in df:
            continue
        first = pd.Timestamp(df["calc_time"].iloc[0])
        first_i = int(np.searchsorted(close_values, np.datetime64(first), side="left"))
        if first_i < len(out):
            out[first_i:, j] = True
    return out


def trailing_funding_signal(funding_rates: np.ndarray, active: np.ndarray,
                            coverage: np.ndarray, *, lookback_bars: int) -> np.ndarray:
    """Negative cross-sectional z-score of trailing realized funding.

    Positive funding is paid by longs and received by shorts, so high positive
    trailing funding enters the short side and low/negative funding enters the
    long side. Rolling means require a full causal lookback; pre-coverage zeros
    remain missing rather than fabricated neutral observations.
    """
    active = active.astype(bool)
    coverage = coverage.astype(bool)
    # A funding settlement at the close cannot also inform a trade priced at
    # that same close. Shift the realized cash-flow panel one bar for signal
    # construction while leaving settlement-time accounting unchanged.
    x = np.where(active & coverage, funding_rates, np.nan)
    x = pd.DataFrame(x).shift(1).to_numpy(dtype=np.float64)
    trailing = pd.DataFrame(x).rolling(
        max(1, int(lookback_bars)), min_periods=max(1, int(lookback_bars))
    ).mean().to_numpy(dtype=np.float64)
    valid = active & coverage & np.isfinite(trailing)
    z = _masked_z(np.where(valid, trailing, 0.0), valid)
    return -z


def current_equity_carry_weights(universe, active: np.ndarray, funding_rates: np.ndarray,
                                 coverage: np.ndarray, cfg: Config, initial_bar: int):
    signal = trailing_funding_signal(
        funding_rates, active, coverage,
        lookback_bars=int(FROZEN_EQUITY_CARRY_CONFIG["lookback_bars"]),
    )
    weights = hysteresis_quantile_weights(
        signal, active,
        entry_quantile=float(FROZEN_EQUITY_CARRY_CONFIG["entry_quantile"]),
        exit_quantile=float(FROZEN_EQUITY_CARRY_CONFIG["exit_quantile"]),
        max_weight=cfg.env_max_weight,
        max_gross=cfg.env_max_gross_leverage,
        initial_bar=initial_bar,
    )
    return weights, signal


def latest_close_complete(universe, data_dir: Path, interval: str,
                          kline_adjust: str | None = None) -> bool:
    """True when every pinned symbol has a candle row at the latest close."""
    if universe.n_bars == 0:
        return False
    target = pd.Timestamp(universe.dates[-1])
    kline_dir = Path(data_dir) / "klines"
    suffix = str(interval).lower()
    for sym in universe.symbols:
        from marketzero.okx_data import okx_klines_cache_path
        path = okx_klines_cache_path(sym, kline_dir, bar=suffix, adjust=kline_adjust)
        if not path.exists():
            return False
        try:
            dates = pd.read_csv(path, usecols=["date"], parse_dates=["date"])["date"]
        except (OSError, ValueError, KeyError):
            return False
        if not len(dates) or pd.Timestamp(dates.iloc[-1]) != target:
            return False
    return True


def load_equity_funding_panel(universe, data_dir: Path):
    frames = []
    from marketzero.okx_data import update_okx_funding_cache
    for sym in universe.symbols:
        frames.append(update_okx_funding_cache(sym, data_dir / "funding"))
    from marketzero.futures_data import align_funding_events_panel
    panel = align_funding_events_panel(frames, list(universe.symbols), universe.dates, "4h")
    return panel, frames


def paper_cycle(cfg: Config, out_dir: Path, verbose: bool = True) -> dict:
    data_dir = out_dir / "okx_cache"
    decisions = _load_decisions(_decisions_path(out_dir))
    symbols = _pinned_universe_symbols(decisions) or list(EQUITY_CARRY_UNIVERSE)
    kline_start = None
    if decisions and decisions[0].get("date"):
        kline_start = pd.Timestamp(decisions[0]["date"]) - pd.Timedelta(days=1)
    universe, quote_volume = load_okx_universe_with_quote_volume(
        cfg, data_dir, symbols, kline_adjust="forward", kline_start=kline_start
    )
    funding_rates, funding_frames = load_equity_funding_panel(universe, data_dir)
    active0 = universe.active.astype(bool)
    active = causal_trailing_quote_volume_mask(
        universe, quote_volume, active0,
        bars_per_day=6,
        lookback_days=int(FROZEN_EQUITY_CARRY_CONFIG["liquidity_lookback_days"]),
        min_quote_volume=float(FROZEN_EQUITY_CARRY_CONFIG["min_trailing_quote_volume"]),
    )
    coverage = funding_coverage_mask(universe, funding_frames)

    decision_bar = universe.n_bars - 1
    decision_date = str(universe.dates[decision_bar])
    complete_close = latest_close_complete(
        universe, data_dir, cfg.data_crypto_interval, kline_adjust="forward"
    )
    fresh = _data_is_fresh(universe, cfg.data_crypto_interval) and complete_close
    have = any(
        (d.get("date") == decision_date) if d.get("date") else d.get("bar_index") == decision_bar
        for d in decisions
    )
    liquidity_snapshot = capture_liquidity_snapshot(universe, out_dir) if fresh else None

    signal_ready = 0
    if decisions and decisions[-1].get("date") == decision_date:
        signal_ready = int(decisions[-1].get("signal_ready_assets", 0))
    if not have and fresh:
        if decisions:
            first_date = decisions[0].get("date")
            loc = universe.dates.get_indexer([np.datetime64(first_date)]) if first_date else np.array([-1])
            first_bar = int(loc[0]) if len(loc) and loc[0] >= 0 else int(decisions[0]["bar_index"])
        else:
            first_bar = decision_bar
        scheduled = (decision_bar - first_bar) % int(FROZEN_EQUITY_CARRY_CONFIG["rebalance_every"]) == 0
        if scheduled:
            all_weights, signal = current_equity_carry_weights(
                universe, active, funding_rates, coverage, cfg, first_bar
            )
            signal_ready = int((active[decision_bar] & np.isfinite(signal[decision_bar])).sum())
            if signal_ready < 4:
                if verbose:
                    print(
                        f"equity funding decision skipped @ {decision_date}: "
                        f"only {signal_ready} liquid finite funding signals"
                    )
            else:
                w = all_weights[decision_bar]
                if decisions:
                    _, _, state_w = replay_carry(
                        cfg, universe, funding_rates, decisions,
                        rebalance_every=int(FROZEN_EQUITY_CARRY_CONFIG["rebalance_every"]),
                    )
                    old_w = state_w.copy()
                else:
                    old_w = np.zeros_like(w)
                stored_w = stored_weight_vector(w)
                executable_w = apply_rebalance_band(stored_w, old_w, cfg.env_rebalance_band)
                execution_estimate = estimate_execution_costs(
                    universe, old_w, executable_w,
                    float(FROZEN_EQUITY_CARRY_CONFIG["paper_equity_usdt"]),
                )
                rec = {
                    "bar_index": int(decision_bar),
                    "date": decision_date,
                    "exchange": "OKX",
                    "instrument_type": "USDT equity/commodity perpetual swap",
                    "signal_source": "OKX realized funding history, full causal 3-day trailing mean",
                    "symbols": list(universe.symbols),
                    "weights": [float(x) for x in stored_w],
                    "signal": {
                        s: None if not np.isfinite(v) else round(float(v), 6)
                        for s, v in zip(universe.symbols, signal[decision_bar])
                    },
                    "signal_ready_assets": signal_ready,
                    "rebalance": True,
                    "rebalance_every": int(FROZEN_EQUITY_CARRY_CONFIG["rebalance_every"]),
                    "execution_estimate": execution_estimate,
                    "model": dict(FROZEN_EQUITY_CARRY_CONFIG),
                    "validation_passed": False,
                    "research_only": True,
                    "caveat": "short-sample artifact-sensitive pilot; prospective falsification only",
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                if not _data_is_fresh(universe, cfg.data_crypto_interval):
                    if verbose:
                        print(f"equity funding decision skipped @ {decision_date}: freshness expired during execution estimation")
                else:
                    decisions.append(rec)
                    _decisions_path(out_dir).parent.mkdir(parents=True, exist_ok=True)
                    with _decisions_path(out_dir).open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if verbose:
                        print(
                            f"new equity funding-carry paper decision @ {decision_date}: "
                            f"gross={float(np.abs(w).sum()):.3f}"
                        )

    curve, stats, last_w = replay_carry(
        cfg, universe, funding_rates, decisions,
        rebalance_every=int(FROZEN_EQUITY_CARRY_CONFIG["rebalance_every"]),
    )
    status = {
        "as_of": decision_date,
        "exchange": "OKX",
        "signal_source": "OKX equity/commodity perpetual funding carry",
        "data_fresh": bool(fresh),
        "latest_close_complete": bool(complete_close),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "stats": stats,
        "last_weights": {
            s: round(float(x), 6)
            for s, x in zip(universe.symbols, last_w)
            if abs(x) > 1e-8
        },
        "gross_exposure": round(float(np.abs(last_w).sum()), 6),
        "net_exposure": round(float(last_w.sum()), 6),
        "validation_passed": False,
        "research_only": True,
        "liquidity_snapshot_captured": bool(liquidity_snapshot),
        "signal_ready_assets": signal_ready,
        "frozen_config": dict(FROZEN_EQUITY_CARRY_CONFIG),
        "updated": datetime.now(timezone.utc).isoformat(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _status_path(out_dir).write_text(json.dumps(status, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(status, indent=2))
    return status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--out-dir", default="artifacts/equity_funding_paper")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=int, default=180)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    if cfg.data_crypto_interval != "4h":
        raise ValueError("equity_funding_paper is frozen to the validated 4h configuration")
    out_dir = Path(args.out_dir)
    if args.once or not args.loop:
        paper_cycle(cfg, out_dir)
        return 0
    while True:
        try:
            paper_cycle(cfg, out_dir)
        except Exception as exc:  # noqa: BLE001 - forward daemon must survive transient API failures
            print(f"equity funding paper cycle error: {exc}", file=sys.stderr)
        time.sleep(max(15, int(args.sleep_secs)))


if __name__ == "__main__":
    raise SystemExit(main())
