from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.equity_funding_paper import (
    funding_coverage_mask,
    latest_close_complete,
    trailing_funding_signal,
)


def test_funding_coverage_starts_at_first_event_close():
    dates = pd.date_range("2026-01-01", periods=6, freq="4h")
    universe = SimpleNamespace(dates=dates, n_bars=len(dates), n_assets=2)
    frames = [
        pd.DataFrame({"calc_time": [dates[1] + pd.Timedelta(hours=2)]}),
        pd.DataFrame({"calc_time": [dates[3] + pd.Timedelta(hours=1)]}),
    ]
    cov = funding_coverage_mask(universe, frames)
    assert cov[1, 0] and not cov[0, 0]
    assert cov[3, 1] and not cov[2, 1]


def test_trailing_funding_signal_requires_full_causal_coverage_and_sign():
    active = np.ones((20, 2), dtype=bool)
    coverage = np.ones_like(active)
    funding = np.zeros((20, 2), dtype=float)
    funding[:, 0] = 0.001
    signal = trailing_funding_signal(funding, active, coverage, lookback_bars=18)
    assert not np.isfinite(signal[17]).any()
    assert np.isfinite(signal[18]).all()
    assert signal[18, 0] < 0.0 < signal[18, 1]


def test_pre_coverage_zeros_do_not_count_toward_lookback():
    active = np.ones((30, 1), dtype=bool)
    coverage = np.ones_like(active)
    coverage[:10, 0] = False
    funding = np.full((30, 1), 0.001)
    signal = trailing_funding_signal(funding, active, coverage, lookback_bars=18)
    assert not np.isfinite(signal[:18, 0]).any()
    # Only one asset exists, so a constant one-asset cross-section still has a finite zero z-score.
    assert not np.isfinite(signal[27, 0])
    assert np.isfinite(signal[28, 0])
    assert abs(signal[28, 0]) < 1e-8


def _write_kline_csv(path, dates):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "date,open,high,low,close,volume,volume_quote\n"
        + "\n".join(f"{d},1,1,1,1,1,1" for d in dates)
        + "\n"
    )


def test_latest_close_complete_requires_every_symbol(tmp_path):
    dates = pd.date_range("2026-01-01", periods=2, freq="4h")
    universe = SimpleNamespace(dates=dates, n_bars=len(dates), symbols=["AAAUSDT", "BBBUSDT"])
    data_dir = tmp_path / "cache"
    for sym in universe.symbols:
        _write_kline_csv(data_dir / "klines" / f"{sym.lower()}_4h.csv", dates)
    assert latest_close_complete(universe, data_dir, "4h")


def test_latest_close_complete_rejects_partial_close(tmp_path):
    dates = pd.date_range("2026-01-01", periods=2, freq="4h")
    universe = SimpleNamespace(dates=dates, n_bars=len(dates), symbols=["AAAUSDT", "BBBUSDT"])
    data_dir = tmp_path / "cache"
    _write_kline_csv(data_dir / "klines" / "aaausdt_4h.csv", dates)
    _write_kline_csv(data_dir / "klines" / "bbbusdt_4h.csv", dates[:-1])
    assert not latest_close_complete(universe, data_dir, "4h")
