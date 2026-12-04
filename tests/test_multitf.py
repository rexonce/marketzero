import numpy as np
import pandas as pd
import pytest

from marketzero.multitf import align_htf_to_base, htf_context_features, time_features


def make_bars(start, n, freq_min, base_px=100.0):
    idx = pd.date_range(start, periods=n, freq=f"{freq_min}min")
    rng = np.random.default_rng(1)
    close = base_px * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    return pd.DataFrame({
        "open": close, "high": close * 1.001, "low": close * 0.999,
        "close": close, "volume": 1.0}, index=idx)


def test_htf_visibility_boundary():
    """The 4h bar 12:00-16:00 is first visible at the 15m bar opening 15:45
    (whose close IS the 4h close); never visible one base bar earlier."""
    base_idx = pd.date_range("2024-01-01", periods=96 * 2, freq="15min")
    htf_idx = pd.date_range("2024-01-01", periods=12, freq="4h")
    htf = pd.DataFrame({"sig": np.arange(12.0)}, index=htf_idx)
    aligned = align_htf_to_base(htf, base_idx, "15m", "4h")
    # htf row 0 opens 00:00 closes 04:00 -> first visible at base open 03:45
    first_visible = aligned.index[aligned["4h_sig"] > 0][0] \
        if (aligned["4h_sig"] > 0).any() else None
    # row 0 is visible from 03:45; row 1 (open 04:00 close 08:00) from 07:45
    at_0345 = aligned.loc[pd.Timestamp("2024-01-01 03:45"), "4h_sig"]
    at_0330 = aligned.loc[pd.Timestamp("2024-01-01 03:30"), "4h_sig"]
    at_0745 = aligned.loc[pd.Timestamp("2024-01-01 07:45"), "4h_sig"]
    at_0744 = aligned.loc[pd.Timestamp("2024-01-01 07:30"), "4h_sig"]
    assert at_0345 == 0.0           # row 0 visible exactly at boundary
    assert at_0330 == 0.0           # one bar earlier: still row 0 (ffill) -- but
    # verify row 1 not visible before its boundary and visible after
    assert at_0745 == 1.0
    assert at_0744 == 0.0


def test_htf_never_uses_unfinished_bar():
    """No base bar may see context from an HTF bar that closes after it."""
    base_idx = pd.date_range("2024-01-01", periods=96 * 4, freq="15min")
    # htf history starts earlier so every base bar has genuine coverage
    # (avoids the zero-fill warm-up region, which is padding not signal)
    htf_idx = pd.date_range("2023-12-30", periods=30, freq="4h")
    htf = pd.DataFrame({"sig": np.arange(30.0)}, index=htf_idx)
    aligned = align_htf_to_base(htf, base_idx, "15m", "4h")
    # for every base bar, the visible htf row's close must be <= base bar's close
    for t in base_idx[:: 7]:  # sample
        v = aligned.loc[t, "4h_sig"]
        htf_open = htf_idx[int(v)]
        htf_close = htf_open + pd.Timedelta(hours=4)
        base_close = t + pd.Timedelta(minutes=15)
        assert htf_close <= base_close, f"leak at {t}: htf close {htf_close} > {base_close}"


def test_time_features_range():
    idx = pd.date_range("2024-01-01", periods=500, freq="15min")
    f = time_features(idx)
    assert f["tod_sin"].between(-1, 1).all()
    assert not f.isna().any().any()
    # same time next day -> same features
    assert f["tod_sin"].iloc[0] == pytest.approx(f["tod_sin"].iloc[96])


def test_context_features_causal_shape():
    df = make_bars("2024-01-01", 300, 240)
    f = htf_context_features(df)
    assert len(f) == 300
    assert not f.isna().any().any()
