"""Regression tests for research-hardening fixes."""
import numpy as np
import pytest
import pandas as pd

from marketzero.alpha_search.search import cross_sectional_dispersion_fraction
from marketzero.config import Config
from marketzero.equities import EquityUniverse
from scripts.crypto_paper import _weights_from_record, replay


def test_cross_sectional_dispersion_rejects_time_varying_but_rankless_signal():
    # Constant across assets on every bar, but varying over time: no cross-sectional
    # ranking exists even though the scalar stddev of the whole panel is nonzero.
    x = np.linspace(-1.0, 1.0, 40)[:, None] * np.ones((1, 5))
    assert cross_sectional_dispersion_fraction(x, 0, 40) == 0.0
    y = x + np.arange(5)[None, :] * 1e-3
    assert cross_sectional_dispersion_fraction(y, 0, 40) == 1.0


def _tiny_universe():
    T, N = 7, 2
    dates = pd.date_range("2024-01-01", periods=T, freq="4h")
    close = np.exp(np.cumsum(np.full((T, N), 0.001), axis=0)) * 100.0
    open_ = close.copy()
    high = close * 1.001
    low = close * 0.999
    vol = np.ones((T, N))
    c2c = np.zeros((T, N)); c2c[1:] = np.log(close[1:] / close[:-1])
    o2o = np.zeros((T, N)); o2o[1:] = c2c[1:]
    return EquityUniverse(
        symbols=["A", "B"], dates=dates, open=open_, high=high, low=low,
        close=close, volume=vol, close_to_close_ret=c2c, open_to_open_ret=o2o,
        close_to_open_ret=np.zeros((T, N)), open_to_close_ret=np.zeros((T, N)),
        source="synthetic",
    )


def test_crypto_paper_decision_symbols_are_explicitly_mapped():
    u = _tiny_universe()
    rec = {"symbols": ["B", "A"], "weights": [0.2, 0.3]}
    np.testing.assert_allclose(_weights_from_record(rec, u), [0.3, 0.2])


def test_crypto_paper_replay_includes_final_executable_bar():
    u = _tiny_universe()
    cfg = Config(
        env_fee_rate=0.0, env_slippage_rate=0.0, env_short_borrow_rate=0.0,
        env_max_weight=1.0, env_max_gross_leverage=1.0, env_rebalance_band=0.0,
        data_bars_per_year=2190,
    )
    decisions = [
        {"bar_index": 1, "symbols": ["A", "B"], "weights": [0.5, -0.5]},
        {"bar_index": 2, "symbols": ["A", "B"], "weights": [0.5, -0.5]},
    ]
    curve, _ = replay(cfg, u, decisions)
    curve3, _, state_w = replay(cfg, u, decisions, return_state=True)
    assert curve3 == curve
    assert state_w.shape == (u.n_assets,)
    # n=7, first decision=1: close execution at t earns t+1, so decisions
    # at bars 1..5 all have realized outcomes through the final close row.
    assert len(curve) == 5
    assert [c["bar"] for c in curve] == [1, 2, 3, 4, 5]


def test_alpha_evaluation_charges_short_borrow_cost():
    from marketzero.alpha_search import evaluate_alpha
    # Asset ordering fixed: first asset always high signal => long, second low => short.
    sig = np.tile(np.array([1.0, -1.0, 0.0]), (40, 1))
    fwd = np.zeros_like(sig)
    no_borrow = evaluate_alpha(sig, fwd, 0, 40, fee_rate=0.0, slippage_rate=0.0,
                               bars_per_year=252, short_borrow_rate=0.0)
    borrow = evaluate_alpha(sig, fwd, 0, 40, fee_rate=0.0, slippage_rate=0.0,
                            bars_per_year=252, short_borrow_rate=0.10)
    assert no_borrow.total_return == 0.0
    assert borrow.total_return < 0.0


def test_next_open_observation_excludes_future_overnight_drift():
    """Public holdings at close t+1 must not depend on the future close->open move.

    Turnover accounting may use hidden execution-time holdings, but exposing them
    at the next close leaks the overnight component of open[t+1]->open[t+2].
    """
    from marketzero.equities import synthetic_equity_universe
    from marketzero.portfolio_env import PortfolioEnv

    u = synthetic_equity_universe(["A", "B", "C"], n_days=80, seed=41)
    start = 20
    alt_o2o = u.open_to_open_ret.copy()
    alt_o2o[start + 2] += np.array([0.09, -0.07, 0.05])

    envs = []
    for o2o in (u.open_to_open_ret, alt_o2o):
        env = PortfolioEnv(
            np.zeros((u.n_bars, u.n_assets, 1), dtype=np.float32),
            u.close_to_close_ret,
            open_to_open_ret=o2o,
            open_to_close_ret=u.open_to_close_ret,
            execution="next_open",
            fee_rate=0.0,
            slippage_rate=0.0,
        )
        env.reset(start=start, episode_len=4)
        obs, reward, _, _ = env.step(np.array([0.4, 0.2, -0.2]))
        envs.append((obs, reward))

    assert envs[0][1] != pytest.approx(envs[1][1], abs=1e-12)
    np.testing.assert_allclose(envs[0][0][-u.n_assets:], envs[1][0][-u.n_assets:], atol=1e-12)
    assert np.abs(envs[0][0][-u.n_assets:] - np.array([0.4, 0.2, -0.2])).sum() > 1e-4


def test_meta_next_open_observation_excludes_future_overnight_drift():
    from marketzero.equities import EquityUniverse, synthetic_equity_universe
    from marketzero.meta_portfolio import MetaPortfolioEnv, build_action_book, compute_meta_features
    from tests.test_meta_portfolio import _dummy_pool

    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=100, seed=43)
    pool = _dummy_pool()
    book = build_action_book(u, pool, long_only=False)
    feats, _ = compute_meta_features(u, book, execution="next_open")
    start = 30

    alt_o2o = u.open_to_open_ret.copy()
    alt_o2o[start + 2] += np.array([0.08, -0.06, 0.04, -0.03])
    u2 = EquityUniverse(
        symbols=u.symbols, dates=u.dates, open=u.open, high=u.high, low=u.low,
        close=u.close, volume=u.volume, close_to_close_ret=u.close_to_close_ret,
        open_to_open_ret=alt_o2o, close_to_open_ret=u.close_to_open_ret,
        open_to_close_ret=u.open_to_close_ret, source=u.source,
    )

    obs = []
    rewards = []
    for uu in (u, u2):
        env = MetaPortfolioEnv(feats, uu, book, execution="next_open", obs_window=4)
        env.reset(start=start, episode_len=4)
        ob, rw, _, _ = env.step(book.n_actions - 1)
        obs.append(ob)
        rewards.append(rw)

    assert rewards[0] != pytest.approx(rewards[1], abs=1e-12)
    np.testing.assert_allclose(obs[0][-u.n_assets:], obs[1][-u.n_assets:], atol=1e-12)


def test_super_signal_latest_observation_includes_holdings_block():
    from marketzero.equities import synthetic_equity_universe
    from marketzero.meta_portfolio import build_action_book, compute_meta_features
    from scripts.super_signal import latest_observation
    from tests.test_meta_portfolio import _dummy_pool

    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=80, seed=47)
    book = build_action_book(u, _dummy_pool(), long_only=False)
    feats, _ = compute_meta_features(u, book, execution="next_open")
    obs = latest_observation(feats, u, book, obs_window=8, current_action=book.n_actions - 1)
    assert obs.shape == (8 * feats.shape[1] + 1 + u.n_assets,)
    np.testing.assert_allclose(obs[-u.n_assets:], book.weights_at(u.n_bars - 1, book.n_actions - 1), atol=1e-7)


def test_crypto_paper_staleness_uses_bar_close_not_open_time():
    from datetime import datetime, timezone
    from scripts.crypto_paper import _data_is_fresh

    u = _tiny_universe()
    # Last tiny-universe bar opens at 2024-01-02 00:00 and closes at 04:00.
    assert _data_is_fresh(u, "4h", datetime(2024, 1, 2, 4, 30, tzinfo=timezone.utc))
    assert not _data_is_fresh(u, "4h", datetime(2024, 1, 2, 4, 31, tzinfo=timezone.utc))
    assert not _data_is_fresh(u, "4h", datetime(2024, 1, 2, 8, 5, tzinfo=timezone.utc))
    assert not _data_is_fresh(u, "4h", datetime(2024, 1, 2, 14, 0, tzinfo=timezone.utc))


def test_crypto_paper_replay_maps_decisions_by_date_not_unstable_index():
    u = _tiny_universe()
    cfg = Config(
        env_fee_rate=0.0, env_slippage_rate=0.0, env_short_borrow_rate=0.0,
        env_max_weight=1.0, env_max_gross_leverage=1.0, env_rebalance_band=0.0,
        data_bars_per_year=2190,
    )
    decisions = [
        {"bar_index": 5, "date": str(u.dates[1]), "symbols": ["A", "B"], "weights": [0.5, -0.5]},
        {"bar_index": 0, "date": str(u.dates[2]), "symbols": ["A", "B"], "weights": [0.5, -0.5]},
    ]
    curve, _ = replay(cfg, u, decisions)
    assert [c["bar"] for c in curve] == [1, 2, 3, 4, 5]


def test_crypto_paper_replay_drifts_holdings_after_first_completed_bar():
    u = _tiny_universe()
    cfg = Config(
        env_fee_rate=0.0, env_slippage_rate=0.0, env_short_borrow_rate=0.0,
        env_max_weight=1.0, env_max_gross_leverage=1.0, env_rebalance_band=0.0,
        data_bars_per_year=2190,
    )
    decisions = [
        {"bar_index": 5, "date": str(u.dates[5]), "symbols": ["A", "B"], "weights": [0.5, 0.0]},
    ]
    curve, target_w, state_w = replay(cfg, u, decisions, return_state=True)
    assert len(curve) == 1
    np.testing.assert_allclose(target_w, [0.5, 0.0])
    assert state_w[0] > 0.5


def test_crypto_paper_ignores_decisions_missing_from_current_calendar():
    u = _tiny_universe()
    cfg = Config(env_fee_rate=0.0, env_slippage_rate=0.0, data_bars_per_year=2190)
    decisions = [
        {"bar_index": 99, "date": "1999-01-01 00:00:00", "symbols": ["A", "B"], "weights": [1.0, 0.0]},
        {"bar_index": 99, "date": str(u.dates[1]), "symbols": ["A", "B"], "weights": [0.5, -0.5]},
    ]
    curve, _ = replay(cfg, u, decisions)
    assert curve and curve[0]["bar"] == 1


def test_alpha_search_smooths_signal_like_production_book():
    from marketzero.alpha_search.search import causal_ema_panel

    x = np.zeros((6, 2))
    x[3:, 0] = 1.0
    x[3:, 1] = -1.0
    y = causal_ema_panel(x, 3.0)
    assert np.all(y[:3] == 0.0)
    assert 0.0 < y[3, 0] < 1.0
    assert y[-1, 0] > y[3, 0]
    np.testing.assert_allclose(y[:, 1], -y[:, 0], atol=1e-12)


def test_deployment_alpha_signal_zscores_before_temporal_smoothing():
    from marketzero.alpha_search.search import causal_ema_panel, deployment_alpha_signal
    from marketzero.alpha_search.search import _cs_zscore_panel

    x = np.array([
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 30.0],   # time-varying cross-sectional scale
        [1.0, 2.0, 3.0],
        [3.0, 2.0, 1.0],
    ])
    correct = causal_ema_panel(_cs_zscore_panel(x), 2.0)
    wrong_order = _cs_zscore_panel(causal_ema_panel(x, 2.0))
    assert not np.allclose(correct, wrong_order)
    np.testing.assert_allclose(deployment_alpha_signal(x, 2.0), correct)

def test_intraday_cache_only_missing_cache_fails_closed(tmp_path):
    from marketzero.intraday import load_intraday

    with pytest.raises(FileNotFoundError):
        load_intraday("NOPEUSDT", "4h", "2020-01-01", tmp_path / "missing.csv", cache_only=True)


def test_intraday_cache_respects_requested_start(tmp_path):
    from marketzero.intraday import load_intraday

    idx = pd.date_range("2019-01-01", periods=20, freq="4h")
    df = pd.DataFrame({
        "open": np.linspace(100.0, 119.0, len(idx)),
        "high": np.linspace(101.0, 120.0, len(idx)),
        "low": np.linspace(99.0, 118.0, len(idx)),
        "close": np.linspace(100.5, 119.5, len(idx)),
        "volume": np.full(len(idx), 10.0),
    }, index=idx)
    path = tmp_path / "x_4h.csv"
    df.to_csv(path)
    out, src = load_intraday("X", "4h", "2019-01-02 08:00:00", path, cache_only=True)
    assert src == "cache"
    assert out.index[0] >= pd.Timestamp("2019-01-02 08:00:00")
    assert len(out) == 12

def test_walkforward_rejects_overlapping_concatenation():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "scripts/walkforward_alpha.py", "--test-bars", "100", "--step-bars", "50"],
        cwd="/home/ubuntu/repos/marketzero", capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode != 0
    assert "never overlap" in (proc.stderr + proc.stdout)

def test_evaluate_alpha_rebalance_band_skips_small_rebalances():
    from marketzero.alpha_search.metrics import evaluate_alpha

    T, N = 30, 3
    rng = np.random.default_rng(4)
    signal = rng.normal(0.0, 0.01, size=(T, N))
    fwd = rng.normal(0.0, 0.002, size=(T, N))
    unbanded = evaluate_alpha(signal, fwd, 0, T, fee_rate=0.001, slippage_rate=0.0, rebalance_band=0.0)
    banded = evaluate_alpha(signal, fwd, 0, T, fee_rate=0.001, slippage_rate=0.0, rebalance_band=0.5)
    assert banded.turnover < unbanded.turnover
    assert banded.total_return > unbanded.total_return

def test_binance_archive_zip_normalizes_microsecond_timestamps():
    import io
    import zipfile
    from marketzero.intraday import _read_klines_zip

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "BTCUSDT-4h-2026-12-13.csv",
            "1797120000000000,1,2,0.5,1.5,10,1797134399999999,20,3,4,5,0\n",
        )
    rows = _read_klines_zip(buf.getvalue())
    assert rows[0][0] == 1797120000000
    assert int(rows[0][6]) == 1797134399999

def test_intraday_archive_refresh_preserves_newer_cached_tail(tmp_path, monkeypatch):
    import marketzero.intraday as intraday

    idx = pd.date_range("2026-12-01", periods=20, freq="4h")
    df = pd.DataFrame({
        "open": np.linspace(100.0, 119.0, len(idx)),
        "high": np.linspace(101.0, 120.0, len(idx)),
        "low": np.linspace(99.0, 118.0, len(idx)),
        "close": np.linspace(100.5, 119.5, len(idx)),
        "volume": np.full(len(idx), 10.0),
    }, index=idx)
    path = tmp_path / "x_4h.csv"
    df.to_csv(path)

    def api_fail(*args, **kwargs):
        raise ConnectionError("api blocked")

    def archive_tail(symbol, interval, start_ms, end_ms, proxy=None):
        ot = int((idx[-2]).timestamp() * 1000)
        ct = ot + 4 * 60 * 60 * 1000 - 1
        return [[ot, "1", "2", "0.5", "1.5", "10", ct, "20", "3", "4", "5", "0"]]

    monkeypatch.setattr(intraday, "_get_klines_chunk", api_fail)
    monkeypatch.setattr(intraday, "_get_archive_klines", archive_tail)
    out, src = intraday.load_intraday("X", "4h", "2026-12-01", path, cache_only=False)
    assert len(out) == 20
    assert out.index[-1] == idx[-1]
    assert float(out["close"].iloc[-2]) == float(df["close"].iloc[-2])
    assert src == "cache"


def test_intraday_cache_only_accepts_timezone_aware_start(tmp_path):
    from marketzero.intraday import load_intraday

    idx = pd.date_range("2020-01-01", periods=20, freq="4h")
    df = pd.DataFrame({
        "open": np.linspace(100.0, 119.0, len(idx)),
        "high": np.linspace(101.0, 120.0, len(idx)),
        "low": np.linspace(99.0, 118.0, len(idx)),
        "close": np.linspace(100.5, 119.5, len(idx)),
        "volume": np.full(len(idx), 10.0),
    }, index=idx)
    path = tmp_path / "x_4h.csv"
    df.to_csv(path)
    out, _ = load_intraday("X", "4h", "2020-01-01T00:00:00Z", path, cache_only=True)
    assert len(out) == 20

def test_intraday_archive_bootstrap_writes_full_history(tmp_path, monkeypatch):
    import marketzero.intraday as intraday

    idx = pd.date_range("2026-01-01", periods=1500, freq="4h")

    def api_fail(*args, **kwargs):
        raise ConnectionError("api blocked")

    def archive_rows(symbol, interval, start_ms, end_ms, proxy=None):
        rows = []
        for ts in idx:
            ot = int(ts.timestamp() * 1000)
            if ot < start_ms:
                continue
            ct = ot + 4 * 60 * 60 * 1000 - 1
            if ct >= end_ms:
                continue
            rows.append([ot, "1", "2", "0.5", "1.5", "10", ct, "20", "3", "4", "5", "0"])
        return rows

    monkeypatch.setattr(intraday, "_get_klines_chunk", api_fail)
    monkeypatch.setattr(intraday, "_get_archive_klines", archive_rows)
    path = tmp_path / "x_4h.csv"
    out, src = intraday.load_intraday("X", "4h", "2026-01-01", path, cache_only=False)
    assert len(out) >= 1400
    assert path.exists()
    cached = pd.read_csv(path, index_col=0, parse_dates=True)
    assert len(cached) == len(out)
    assert src == "binance"

def test_archive_gap_fill_only_bridges_short_outages():
    from marketzero.intraday import _fill_archive_gaps

    step = 4 * 60 * 60 * 1000
    rows = []
    for i in [0, 2, 3]:
        ot = i * step
        rows.append([ot, "1", "2", "0.5", "1.5", "10", ot + step - 1, "20", "3", "4", "5", "0"])
    filled = _fill_archive_gaps(rows, "4h")
    assert len(filled) == 4
    assert filled[1][0] == step
    assert float(filled[1][4]) == 1.5
    assert float(filled[1][5]) == 0.0

    sparse = [rows[0], [8 * step, "1", "2", "0.5", "1.5", "10", 9 * step - 1, "20", "3", "4", "5", "0"]]
    with pytest.raises(ValueError, match="internal gap"):
        _fill_archive_gaps(sparse, "4h")

def test_archive_get_retries_http_block_through_proxy(monkeypatch):
    import marketzero.intraday as intraday

    class Resp:
        def __init__(self, code):
            self.status_code = code
            self.content = b""

    calls = []
    def fake_get(url, proxies=None, timeout=0):
        calls.append(proxies)
        return Resp(403 if proxies is None else 200)

    monkeypatch.setattr(intraday.requests, "get", fake_get)
    resp = intraday._archive_get("https://example.test/file.zip", "socks5h://proxy", 1)
    assert resp.status_code == 200
    assert calls == [None, {"http": "socks5h://proxy", "https": "socks5h://proxy"}]

def test_archive_get_raises_when_proxy_transport_fails(monkeypatch):
    import marketzero.intraday as intraday

    class Resp:
        status_code = 403
        content = b""

    calls = []
    def fake_get(url, proxies=None, timeout=0):
        calls.append(proxies)
        if proxies is None:
            return Resp()
        raise OSError("proxy offline")

    monkeypatch.setattr(intraday.requests, "get", fake_get)
    with pytest.raises(intraday.ArchiveTransportError):
        intraday._archive_get("https://example.test/file.zip", "socks5h://proxy", 1)
    assert len(calls) == 2


def test_archive_scan_stops_at_transport_failure_without_leapfrogging(monkeypatch):
    import io
    import zipfile
    import marketzero.intraday as intraday

    def month_zip(month_start):
        idx = pd.date_range(month_start, periods=6, freq="4h")
        lines = []
        for ts in idx:
            ot = int(ts.timestamp() * 1000)
            ct = ot + 4 * 60 * 60 * 1000 - 1
            lines.append(f"{ot},1,2,0.5,1.5,10,{ct},20,3,4,5,0\n")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("x.csv", "".join(lines))
        return buf.getvalue()

    class Resp:
        def __init__(self, content):
            self.status_code = 200
            self.content = content

    urls = []
    def fake_get(url, proxy=None, timeout=0):
        urls.append(url)
        if "2020-01" in url:
            return Resp(month_zip(pd.Timestamp("2020-01-01")))
        raise intraday.ArchiveTransportError("blocked")

    monkeypatch.setattr(intraday, "_archive_get", fake_get)
    start = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
    end = int(pd.Timestamp("2020-03-01", tz="UTC").timestamp() * 1000)
    rows = intraday._get_archive_klines("X", "4h", start, end, proxy=None)
    assert len(rows) == 6
    assert len(urls) == 2


def test_walkforward_meta_alpha_pool_requires_time_cutoff_metadata():
    from pathlib import Path
    import sys
    from marketzero.alpha_search import AlphaPool
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from walkforward_meta_policy import _alpha_pool_contamination_cutoff

    pool = AlphaPool(metadata={"train_range": [10, 100], "val_range": [105, 200], "execution": "close"})
    assert _alpha_pool_contamination_cutoff(pool) == 200
    try:
        _alpha_pool_contamination_cutoff(AlphaPool())
    except ValueError as exc:
        assert "cannot be certified out-of-sample" in str(exc)
    else:
        raise AssertionError("missing metadata accepted")


def test_binance_klines_falls_back_to_public_market_data_mirror(monkeypatch):
    from marketzero import intraday

    urls = []

    class Resp:
        def __init__(self, code, payload=None):
            self.status_code = code
            self._payload = payload or []

        def raise_for_status(self):
            if self.status_code >= 400:
                raise ConnectionError(f"http {self.status_code}")

        def json(self):
            return self._payload

    def fake_get(url, **kwargs):
        urls.append(url)
        if "api.binance.com" in url:
            return Resp(451)
        return Resp(200, [[1, "1", "1", "1", "1", "1", 2, "1", 1, "1", "1", 1]])

    monkeypatch.setattr(intraday.requests, "get", fake_get)
    rows = intraday._get_klines_chunk("BTCUSDT", "4h", 0, 10, None, retries=1)
    assert len(rows) == 1
    assert urls == [
        "https://api.binance.com/api/v3/klines",
        "https://data-api.binance.vision/api/v3/klines",
    ]


def test_crypto_paper_replay_holds_positions_between_scheduled_rebalances():
    u = _tiny_universe()
    u.close_to_close_ret[:, 0] = 0.001
    u.close_to_close_ret[:, 1] = -0.001
    cfg = Config(
        env_fee_rate=0.0, env_slippage_rate=0.0, env_short_borrow_rate=0.0,
        env_max_weight=1.0, env_max_gross_leverage=1.0, env_rebalance_band=0.0,
        data_bars_per_year=2190,
    )
    base = {"bar_index": 1, "symbols": ["A", "B"], "weights": [0.5, -0.5]}
    every_curve, _ = replay(cfg, u, [dict(base)])
    held = dict(base, rebalance_every=3)
    held_curve, _ = replay(cfg, u, [held])
    assert sum(c["turnover"] for c in held_curve) < sum(c["turnover"] for c in every_curve)


def test_ml_paper_imports_and_freezes_research_config():
    import scripts.ml_paper as ml_paper

    assert ml_paper.FROZEN_ML_CONFIG["label_horizon"] == 24
    assert ml_paper.FROZEN_ML_CONFIG["validation_dsr_funding_adjusted"] < 0.95
