"""Cross-exchange forward paper tracker for the crowding-fade hypothesis.

The signal uses only completed Binance daily positioning-metrics archives with a
frozen 24h observation lag. Execution/replay uses public OKX perpetual data. This
is a research-only falsification experiment: validation remains below the DSR
hurdle, component ablations are unstable, and no live order capability exists.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.config import Config
from marketzero.futures_metrics import (
    POSITIONING_FEATURE_NAMES,
    build_positioning_features,
    load_futures_metrics_panel,
)
from marketzero.ml_alpha import hysteresis_quantile_weights
from marketzero.pit_crypto import build_point_in_time_universe_from_frames
from marketzero.intraday import TF_MINUTES
from marketzero.okx_data import update_okx_klines_cache
from scripts.crypto_paper import (
    _data_is_fresh,
    _decision_bar,
    _load_decisions,
    _pinned_universe_symbols,
)
from scripts.funding_carry_paper import (
    LIQUID_SYMBOLS,
    apply_rebalance_band,
    capture_liquidity_snapshot,
    estimate_execution_costs,
    load_okx_funding_panel,
    replay_carry,
    stored_weight_vector,
)

FROZEN_CROWD_CONFIG = {
    "entry_quantile": 0.25,
    "exit_quantile": 0.45,
    "rebalance_every": 24,
    "observation_lag_minutes": 1440,
    "min_trailing_quote_volume": 20_000_000.0,
    "liquidity_lookback_days": 30,
    "paper_equity_usdt": 100000.0,
    "validation_dsr_liquid18_lag1440": 0.4897,
    "validation_note": "near but below hurdle before expanded multiple-testing/survivorship controls; research-only",
}


def okx_bar_for_interval(interval: str) -> str:
    mins = int(TF_MINUTES[interval])
    if mins % 60 == 0:
        return f"{mins // 60}H"
    return f"{mins}m"


def bars_per_day_for_interval(interval: str) -> int:
    return max(1, int(round(24 * 60 / int(TF_MINUTES[interval]))))


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "crowding_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "crowding_status.json"


def load_okx_universe_with_quote_volume(cfg: Config, data_dir: Path, symbols: list[str]):
    bar = okx_bar_for_interval(cfg.data_crypto_interval)
    frames = {sym: update_okx_klines_cache(sym, data_dir / "klines", bar=bar) for sym in symbols}
    universe = build_point_in_time_universe_from_frames(
        frames, cfg.data_crypto_interval, source="okx-usdt-swap-crowding-paper"
    )
    quote_volume = np.zeros((universe.n_bars, universe.n_assets), dtype=np.float64)
    for j, sym in enumerate(universe.symbols):
        df = frames[sym].reindex(universe.dates)
        if "volume_quote" in df:
            quote_volume[:, j] = np.nan_to_num(
                df["volume_quote"].to_numpy(dtype=np.float64), nan=0.0
            )
    return universe, quote_volume


def causal_trailing_quote_volume_mask(
    universe,
    quote_volume: np.ndarray,
    active: np.ndarray,
    *,
    bars_per_day: int,
    lookback_days: int,
    min_quote_volume: float,
) -> np.ndarray:
    """Causal rolling median quote-volume mask for OKX candle quote volume."""
    window = max(1, int(round(float(lookback_days) * int(bars_per_day))))
    min_periods = max(1, int(np.ceil(window * 2.0 / 3.0)))
    trailing = pd.DataFrame(quote_volume).rolling(
        window, min_periods=min_periods
    ).median().shift(1).to_numpy(dtype=np.float64)
    return active.astype(bool) & (trailing * int(bars_per_day) >= float(min_quote_volume))


def load_crowding_metrics_panel(cfg: Config, universe, cache_dir: Path) -> np.ndarray:
    end = pd.Timestamp.utcnow().tz_localize(None).normalize() - pd.Timedelta(days=1)
    start = universe.dates[0].normalize()
    return load_futures_metrics_panel(
        list(universe.symbols), universe.dates, cfg.data_crypto_interval,
        start, end,
        cache_dir=cache_dir,
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=False,
        observation_lag_minutes=int(FROZEN_CROWD_CONFIG["observation_lag_minutes"]),
    )


def current_crowding_weights(universe, active: np.ndarray, metrics_panel: np.ndarray,
                             cfg: Config, initial_bar: int, bars_per_day: int):
    feats = build_positioning_features(metrics_panel, active, bars_per_day=bars_per_day)
    idx = POSITIONING_FEATURE_NAMES.index("crowd_composite_z")
    signal = -feats[:, :, idx].astype(np.float64)
    weights = hysteresis_quantile_weights(
        signal, active,
        entry_quantile=float(FROZEN_CROWD_CONFIG["entry_quantile"]),
        exit_quantile=float(FROZEN_CROWD_CONFIG["exit_quantile"]),
        max_weight=cfg.env_max_weight,
        max_gross=cfg.env_max_gross_leverage,
        initial_bar=initial_bar,
    )
    return weights, signal


def paper_cycle(cfg: Config, out_dir: Path, metrics_cache_dir: Path, verbose: bool = True) -> dict:
    data_dir = out_dir / "okx_cache"
    decisions = _load_decisions(_decisions_path(out_dir))
    symbols = _pinned_universe_symbols(decisions) or list(LIQUID_SYMBOLS)
    universe, quote_volume = load_okx_universe_with_quote_volume(cfg, data_dir, symbols)
    bars_per_day = bars_per_day_for_interval(cfg.data_crypto_interval)
    funding_rates = load_okx_funding_panel(universe, data_dir, cfg.data_crypto_interval)
    active0 = universe.active.astype(bool)
    active = causal_trailing_quote_volume_mask(
        universe, quote_volume, active0,
        bars_per_day=bars_per_day,
        lookback_days=int(FROZEN_CROWD_CONFIG["liquidity_lookback_days"]),
        min_quote_volume=float(FROZEN_CROWD_CONFIG["min_trailing_quote_volume"]),
    )
    metrics_panel = load_crowding_metrics_panel(cfg, universe, metrics_cache_dir)

    decision_bar = universe.n_bars - 1
    decision_date = str(universe.dates[decision_bar])
    fresh = _data_is_fresh(universe, cfg.data_crypto_interval)
    have = any(
        (d.get("date") == decision_date) if d.get("date") else d.get("bar_index") == decision_bar
        for d in decisions
    )

    liquidity_snapshot = None
    if fresh:
        liquidity_snapshot = capture_liquidity_snapshot(universe, out_dir)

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
        scheduled = (decision_bar - first_bar) % int(FROZEN_CROWD_CONFIG["rebalance_every"]) == 0
        if scheduled:
            all_weights, signal = current_crowding_weights(
                universe, active, metrics_panel, cfg, first_bar, bars_per_day
            )
            signal_ready = int((active[decision_bar] & np.isfinite(signal[decision_bar])).sum())
            if signal_ready < 4:
                if verbose:
                    print(
                        f"crowding decision skipped @ {decision_date}: "
                        f"only {signal_ready} liquid finite positioning signals"
                    )
            else:
                w = all_weights[decision_bar]
                if decisions:
                    _, _, state_w = replay_carry(
                        cfg, universe, funding_rates, decisions,
                        rebalance_every=int(FROZEN_CROWD_CONFIG["rebalance_every"]),
                    )
                    old_w = state_w.copy()
                else:
                    old_w = np.zeros_like(w)
                stored_w = stored_weight_vector(w)
                executable_w = apply_rebalance_band(stored_w, old_w, cfg.env_rebalance_band)
                execution_estimate = estimate_execution_costs(
                    universe, old_w, executable_w,
                    float(FROZEN_CROWD_CONFIG["paper_equity_usdt"]),
                )
                rec = {
                    "bar_index": int(decision_bar),
                    "date": decision_date,
                    "exchange": "OKX",
                    "instrument_type": "USDT perpetual swap",
                    "signal_source": "Binance USD-M daily positioning metrics, 24h lag",
                    "symbols": list(universe.symbols),
                    "weights": [float(x) for x in stored_w],
                    "signal": {
                        s: None if not np.isfinite(v) else round(float(v), 6)
                        for s, v in zip(universe.symbols, signal[decision_bar])
                    },
                    "signal_ready_assets": signal_ready,
                    "rebalance": True,
                    "rebalance_every": int(FROZEN_CROWD_CONFIG["rebalance_every"]),
                    "execution_estimate": execution_estimate,
                    "model": dict(FROZEN_CROWD_CONFIG),
                    "validation_passed": False,
                    "research_only": True,
                    "caveat": "below-hurdle component-sensitive historical validation; cross-exchange forward falsification only",
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                if not _data_is_fresh(universe, cfg.data_crypto_interval):
                    if verbose:
                        print(f"crowding decision skipped @ {decision_date}: freshness expired during execution estimation")
                else:
                    decisions.append(rec)
                    _decisions_path(out_dir).parent.mkdir(parents=True, exist_ok=True)
                    with _decisions_path(out_dir).open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if verbose:
                        print(
                            f"new crowding-fade paper decision @ {decision_date}: "
                            f"gross={float(np.abs(w).sum()):.3f}"
                        )

    curve, stats, last_w = replay_carry(
        cfg, universe, funding_rates, decisions,
        rebalance_every=int(FROZEN_CROWD_CONFIG["rebalance_every"]),
    )
    status = {
        "as_of": decision_date,
        "exchange": "OKX",
        "signal_source": "Binance positioning metrics / OKX execution replay",
        "data_fresh": bool(fresh),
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
        "cross_exchange": True,
        "liquidity_snapshot_captured": bool(liquidity_snapshot),
        "signal_ready_assets": signal_ready,
        "frozen_config": dict(FROZEN_CROWD_CONFIG),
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
    ap.add_argument("--out-dir", default="artifacts/crowding_paper")
    ap.add_argument("--metrics-cache-dir", default="artifacts/binance_futures_metrics")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=int, default=180)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    metrics_cache_dir = cfg.resolved_path(args.metrics_cache_dir)
    if args.loop:
        while True:
            try:
                paper_cycle(cfg, out_dir, metrics_cache_dir, verbose=True)
            except Exception as exc:  # noqa: BLE001 - daemon survives transient public-data failures
                print(f"crowding paper cycle error: {exc}", flush=True)
            time.sleep(args.sleep_secs)
    else:
        paper_cycle(cfg, out_dir, metrics_cache_dir, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
