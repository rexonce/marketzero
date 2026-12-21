import numpy as np
import pandas as pd
import pytest

from marketzero.hierarchy import build_hierarchy, direction


def frame(opens):
    close = 100 * np.exp(np.linspace(0, 0.02, len(opens)))
    return pd.DataFrame({
        "open": close * 0.999,
        "high": close * 1.001,
        "low": close * 0.998,
        "close": close,
        "volume": np.full(len(opens), 10.0),
    }, index=pd.DatetimeIndex(opens))


def test_higher_timeframe_context_is_closed_before_use():
    opens = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC")
    features, close = build_hierarchy(frame(opens), "crypto", "1h", "2024-01-01T08:00:00Z", levels=("4h",))
    before = close.index < pd.Timestamp("2024-01-01T04:00:00Z")
    assert features.loc[before, "4h_body"].isna().all()
    assert np.isfinite(features.loc[pd.Timestamp("2024-01-01T04:00:00Z"), "4h_body"])


def test_missing_slot_is_explicit_and_direction_rejects_gap_crossing():
    opens = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC").delete(5)
    features, close = build_hierarchy(frame(opens), "crypto", "1h", "2024-01-01T12:00:00Z", levels=())
    assert pd.isna(close.loc[pd.Timestamp("2024-01-01T06:00:00Z")])
    labels = direction(close, 2)
    assert pd.isna(labels.loc[pd.Timestamp("2024-01-01T04:00:00Z")])
    assert pd.isna(labels.loc[pd.Timestamp("2024-01-01T05:00:00Z")])
    assert features.index.is_monotonic_increasing
