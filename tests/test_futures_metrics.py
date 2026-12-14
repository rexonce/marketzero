import io
import zipfile

import numpy as np
import pandas as pd

from marketzero.futures_metrics import (
    METRIC_COLUMNS,
    align_metrics_to_bars,
    read_metrics_zip,
)


def metrics_zip(rows):
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BTCUSDT-metrics-2024-01-01.csv", df.to_csv(index=False))
    return buf.getvalue()


def test_read_metrics_zip_parses_positioning_schema():
    content = metrics_zip([{
        "create_time": "2024-01-01 00:00:00",
        "symbol": "BTCUSDT",
        "sum_open_interest": "1.5",
        "sum_open_interest_value": "100.0",
        "count_toptrader_long_short_ratio": "1.1",
        "sum_toptrader_long_short_ratio": "1.2",
        "count_long_short_ratio": "1.3",
        "sum_taker_long_short_vol_ratio": "1.4",
    }])
    out = read_metrics_zip(content)
    assert list(out.columns) == ["create_time", *METRIC_COLUMNS]
    assert out.loc[0, "sum_open_interest"] == np.float32(1.5)
    assert out.loc[0, "count_long_short_ratio"] == np.float32(1.3)


def test_metrics_alignment_uses_preclose_observation_not_same_close():
    times = pd.date_range("2024-01-01 03:50:00", periods=3, freq="5min")
    frame = pd.DataFrame({
        "create_time": times,
        "sum_open_interest": [1.0, 2.0, 3.0],
        "sum_open_interest_value": [10.0, 20.0, 30.0],
        "count_toptrader_long_short_ratio": [1.0, 2.0, 3.0],
        "sum_toptrader_long_short_ratio": [1.0, 2.0, 3.0],
        "count_long_short_ratio": [1.0, 2.0, 3.0],
        "sum_taker_long_short_vol_ratio": [1.0, 2.0, 3.0],
    })
    dates = pd.DatetimeIndex(["2024-01-01 00:00:00"])
    out = align_metrics_to_bars(frame, dates, "4h", observation_lag_minutes=5)
    assert out.iloc[0]["metric_time"] == pd.Timestamp("2024-01-01 03:55:00")
    assert out.iloc[0]["sum_open_interest"] == 2.0


def test_metrics_alignment_marks_stale_data_missing():
    frame = pd.DataFrame({
        "create_time": [pd.Timestamp("2024-01-01 01:00:00")],
        **{c: [1.0] for c in METRIC_COLUMNS},
    })
    out = align_metrics_to_bars(
        frame, pd.DatetimeIndex(["2024-01-01 00:00:00"]), "4h",
        observation_lag_minutes=5, max_staleness_minutes=60,
    )
    assert pd.isna(out.iloc[0]["metric_time"])
    assert not np.isfinite(out.iloc[0]["sum_open_interest"])


def test_positioning_features_are_causal_and_preserve_missing():
    from marketzero.futures_metrics import build_positioning_features

    T, N, C = 30, 4, 6
    base = np.ones((T, N, C), dtype=np.float32)
    active = np.ones((T, N), dtype=bool)
    a = base.copy()
    b = base.copy()
    b[20:, 0, 3] = 5.0
    fa = build_positioning_features(a, active, bars_per_day=6, smooth_bars=3)
    fb = build_positioning_features(b, active, bars_per_day=6, smooth_bars=3)
    np.testing.assert_allclose(fa[:20], fb[:20], equal_nan=True)
    assert fa.shape == (T, N, 7)
    bad = base.copy()
    bad[:, 0, 3] = 0.0
    out = build_positioning_features(bad, active, bars_per_day=6, smooth_bars=3)
    assert np.isnan(out[10, 0, 1])


def test_metrics_frame_gap_detection_rejects_missing_interior_day():
    from marketzero.futures_metrics import _has_interior_day_gaps

    frame = pd.DataFrame({
        "create_time": list(pd.date_range("2024-01-01", periods=2, freq="D")) +
                       [pd.Timestamp("2024-01-04")],
        **{c: [1.0, 1.0, 1.0] for c in METRIC_COLUMNS},
    })
    assert _has_interior_day_gaps(frame)
    complete = pd.DataFrame({
        "create_time": pd.date_range("2024-01-01", periods=4, freq="D"),
        **{c: [1.0] * 4 for c in METRIC_COLUMNS},
    })
    assert not _has_interior_day_gaps(complete)


def test_open_interest_change_uses_base_quantity_not_quote_value():
    from marketzero.futures_metrics import build_positioning_features

    T, N, C = 30, 4, 6
    active = np.ones((T, N), dtype=bool)
    a = np.ones((T, N, C), dtype=np.float32)
    b = a.copy()
    b[:, :, 1] *= np.linspace(1.0, 3.0, T)[:, None]
    fa = build_positioning_features(a, active, bars_per_day=6, smooth_bars=3)
    fb = build_positioning_features(b, active, bars_per_day=6, smooth_bars=3)
    np.testing.assert_allclose(fa[:, :, 4:6], fb[:, :, 4:6], equal_nan=True)


def test_metrics_partial_day_detection():
    from marketzero.futures_metrics import _partial_metric_days

    times = list(pd.date_range("2024-01-01", periods=100, freq="5min"))
    times += list(pd.date_range("2024-01-02", periods=287, freq="5min"))
    frame = pd.DataFrame({
        "create_time": times,
        **{c: [1.0] * len(times) for c in METRIC_COLUMNS},
    })
    assert _partial_metric_days(frame) == {pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")}
    complete = pd.DataFrame({
        "create_time": pd.date_range("2024-01-02", periods=288, freq="5min"),
        **{c: [1.0] * 288 for c in METRIC_COLUMNS},
    })
    assert _partial_metric_days(complete) == set()


def test_narrow_metrics_refetch_preserves_broader_cache(tmp_path, monkeypatch):
    from marketzero import futures_metrics as fm

    def frame_for(day, rows=288):
        return pd.DataFrame({
            "create_time": pd.date_range(day, periods=rows, freq="5min"),
            **{c: [1.0] * rows for c in METRIC_COLUMNS},
        })

    cached = pd.concat([
        frame_for("2024-01-01"), frame_for("2024-01-02"), frame_for("2024-01-03", 100),
    ], ignore_index=True)
    cache_path = fm.metrics_frame_cache_path("BTCUSDT", tmp_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached.to_pickle(cache_path, compression="gzip")

    monkeypatch.setattr(
        fm, "_fetch_or_read_metrics_day",
        lambda symbol, day, cache_dir, proxy=None, cache_only=False: frame_for(day),
    )
    out = fm.load_futures_metrics(
        "BTCUSDT", "2024-01-03", "2024-01-03", tmp_path,
        cache_only=False, workers=1,
    )
    assert len(out) == 288
    stored = pd.read_pickle(cache_path)
    assert stored["create_time"].min() == pd.Timestamp("2024-01-01")
    assert stored["create_time"].max() == pd.Timestamp("2024-01-03 23:55")
    assert len(stored) == 288 * 3
