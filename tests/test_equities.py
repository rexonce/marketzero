"""Tests for multi-asset U.S. equities loader, calendar alignment, and causal features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketzero.config import Config
from marketzero.equities import (
    PanelFeatureScaler,
    _adjust_ohlc,
    _build_universe,
    compute_equity_features,
    load_equity_universe,
    synthetic_equity_universe,
)


def test_adjust_ohlc_applies_split_and_dividend_ratio():
    idx = pd.date_range("2024-01-02", periods=3, freq="B")
    df = pd.DataFrame(
        {
            "open": [200.0, 210.0, 105.0],
            "high": [210.0, 220.0, 110.0],
            "low": [196.0, 204.0, 102.0],
            "close": [204.0, 216.0, 108.0],
            "volume": [1e6, 1e6, 2e6],
        },
        index=idx,
    )
    # 2-for-1 split on day 3: historical adjclose is half of raw close
    adjclose = pd.Series([102.0, 108.0, 108.0], index=idx)
    adj = _adjust_ohlc(df, adjclose)
    assert adj["close"].iloc[0] == pytest.approx(102.0)
    assert adj["open"].iloc[0] == pytest.approx(100.0)
    # No artificial -50% jump across split date
    assert adj["close"].iloc[1] == pytest.approx(adj["close"].iloc[2])


def test_synthetic_equity_universe_deterministic_and_aligned():
    u1 = synthetic_equity_universe(["AAPL", "MSFT", "NVDA"], n_days=300, seed=11)
    u2 = synthetic_equity_universe(["AAPL", "MSFT", "NVDA"], n_days=300, seed=11)
    assert u1.n_bars == 300 and u1.n_assets == 3
    assert np.allclose(u1.close, u2.close)
    assert np.allclose(u1.open, u2.open)
    assert (u1.close > 0).all() and (u1.open > 0).all()
    assert u1.source == "synthetic"


def test_build_universe_aligns_to_common_trading_calendar():
    idx_a = pd.date_range("2024-01-02", periods=10, freq="B")
    idx_b = idx_a.delete([2, 7])  # ticker B missing 2 dates
    mk = lambda idx: pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1e5},
        index=idx,
    )
    u = _build_universe(["AAA", "BBB"], {"AAA": mk(idx_a), "BBB": mk(idx_b)},
                        source="cache", warn_survivorship=False)
    assert u.n_bars == 8
    assert list(u.dates) == list(idx_b)


def test_load_equity_universe_fallback_never_mixes_sources(tmp_path, monkeypatch):
    import marketzero.equities as eq

    def fail_fetch(*_a, **_kw):
        raise ConnectionError("offline")

    monkeypatch.setattr(eq, "fetch_yahoo_equity_daily", fail_fetch)
    u = load_equity_universe(["AAPL", "MSFT"], "2020-01-01", tmp_path,
                             synthetic_days=250, synthetic_seed=5)
    assert u.source == "synthetic (network unavailable)"
    assert u.n_bars == 250 and u.n_assets == 2


def test_equity_features_strictly_causal():
    """Mutating any bars after day t must not alter features at day <= t."""
    u = synthetic_equity_universe(["AAPL", "MSFT", "NVDA", "SPY"], n_days=320, seed=3)
    f_orig, names = compute_equity_features(u, feat_window=5)
    assert f_orig.shape == (320, 4, len(names))
    assert np.isfinite(f_orig).all()

    t = 240
    # Perturb everything strictly after day t
    u_mut = synthetic_equity_universe(["AAPL", "MSFT", "NVDA", "SPY"], n_days=320, seed=3)
    u_mut.close[t + 1:] *= 3.5
    u_mut.open[t + 1:] *= 3.5
    u_mut.high[t + 1:] *= 3.5
    u_mut.low[t + 1:] *= 3.5
    u_mut.volume[t + 1:] *= 10.0
    u_mut.close_to_close_ret[t + 1:] += 0.25
    u_mut.close_to_open_ret[t + 1:] += 0.10
    u_mut.open_to_close_ret[t + 1:] += 0.15

    f_mut, _ = compute_equity_features(u_mut, feat_window=5)
    assert np.array_equal(f_orig[:t + 1], f_mut[:t + 1])


def test_panel_feature_scaler_roundtrip():
    rng = np.random.default_rng(0)
    panel = rng.normal(2.0, 3.0, size=(50, 4, 6)).astype(np.float32)
    sc = PanelFeatureScaler().fit(panel[:30])
    out = sc.transform(panel)
    sc2 = PanelFeatureScaler.from_state(sc.state())
    assert np.allclose(out, sc2.transform(panel))
    assert np.abs(out[:30].mean(axis=(0, 1))).max() < 1e-5


def test_equities_us_yaml_loads_config():
    cfg = Config.from_yaml(Config().resolved_path("configs/equities_us.yaml"))
    assert len(cfg.data_universe) == 10
    assert cfg.data_bars_per_year == 252
    assert cfg.env_execution == "next_open"
    assert cfg.env_short_borrow_rate == pytest.approx(0.01)
    assert cfg.env_max_weight == pytest.approx(0.25)


def test_load_equity_universe_respects_requested_start_and_refreshes_stale_cache(tmp_path, monkeypatch):
    import marketzero.equities as eq

    idx_full = pd.date_range("2020-01-02", periods=60, freq="B")
    mk = lambda idx: pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1e5},
        index=idx,
    )
    # Pre-populate a cached CSV starting at 2020-01-02 and ending early (first 40 bars)
    mk(idx_full[:40]).to_csv(tmp_path / "aaa_1d.csv")

    fetched: list[tuple[str, str]] = []

    def fake_fetch(sym, start, **_kw):
        fetched.append((sym, start))
        return mk(idx_full).loc[pd.Timestamp(start):]

    monkeypatch.setattr(eq, "fetch_yahoo_equity_daily", fake_fetch)

    # 1. Later start date slices cached data without refetching
    u_later = load_equity_universe(
        ["AAA"], "2020-01-20", tmp_path, min_bars=10, warn_survivorship=False
    )
    assert u_later.dates[0] >= pd.Timestamp("2020-01-20")
    assert fetched == []

    # 2. Adding a newer ticker BBB with a later start refreshes stale AAA
    #    while preserving AAA's earlier cached history on disk
    u_both = load_equity_universe(
        ["AAA", "BBB"], "2020-01-20", tmp_path, min_bars=10, warn_survivorship=False
    )
    assert u_both.dates[0] >= pd.Timestamp("2020-01-20")
    assert u_both.dates[-1] == idx_full[-1]
    assert {s for s, _ in fetched} == {"AAA", "BBB"}
    aaa_cached = pd.read_csv(tmp_path / "aaa_1d.csv", index_col=0, parse_dates=True)
    assert aaa_cached.index.min() == idx_full[0]

