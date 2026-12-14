import numpy as np
import pandas as pd

from marketzero import futures_data


def test_funding_panel_aligns_subsecond_jitter_to_close(monkeypatch, tmp_path):
    dates = pd.date_range("2024-01-01", periods=3, freq="4h")
    df = pd.DataFrame({
        "calc_time": [pd.Timestamp("2024-01-01 04:00:00.001")],
        "funding_interval_hours": [8.0],
        "last_funding_rate": [0.001],
    })
    monkeypatch.setattr(futures_data, "load_funding_rates", lambda *a, **k: df)
    panel = futures_data.load_funding_panel(["BTCUSDT"], dates, "4h", cache_dir=tmp_path, cache_only=True)
    assert panel.shape == (3, 1)
    assert panel[0, 0] == 0.001
    assert np.all(panel[1:, 0] == 0.0)


def test_funding_panel_assigns_intrabar_settlement_to_containing_close(monkeypatch, tmp_path):
    dates = pd.date_range("2024-01-01", periods=3, freq="4h")
    df = pd.DataFrame({
        "calc_time": [pd.Timestamp("2024-01-01 02:00:00")],
        "funding_interval_hours": [2.0],
        "last_funding_rate": [0.001],
    })
    monkeypatch.setattr(futures_data, "load_funding_rates", lambda *a, **k: df)
    panel = futures_data.load_funding_panel(["SOLUSDT"], dates, "4h", cache_dir=tmp_path, cache_only=True)
    assert panel[0, 0] == 0.001
    assert np.all(panel[1:, 0] == 0.0)


def test_funding_loader_reads_archived_schema():
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "BTCUSDT-fundingRate-2024-01.csv",
            "calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.0001\n",
        )
    rows = futures_data._read_funding_zip(buf.getvalue())
    assert rows == [[1704067200000, 8, 0.0001]]


def test_funding_loader_rescans_widened_historical_range(monkeypatch, tmp_path):
    cache = tmp_path / "btcusdt_funding.csv"
    cache.write_text(
        "calc_time,funding_interval_hours,last_funding_rate\n"
        "2024-06-01 00:00:00,8,0.0001\n"
    )
    seen = []

    def fake_fetch(symbol, month, proxy):
        seen.append(month)
        if str(month) == "2024-01":
            return [[1704067200000, 8, 0.0002]]
        return []

    monkeypatch.setattr(futures_data, "_fetch_funding_month", fake_fetch)
    monkeypatch.setattr(futures_data.pd, "Timestamp", pd.Timestamp)
    df = futures_data.load_funding_rates(
        "BTCUSDT", "2024-01-01", tmp_path, cache_only=False, workers=2
    )
    assert pd.Period("2024-01", freq="M") in seen
    assert df["calc_time"].min() == pd.Timestamp("2024-01-01")


def test_futures_klines_loader_uses_um_archive_and_caches(monkeypatch, tmp_path):
    import marketzero.intraday as intraday

    base_ms = int(pd.Timestamp("2024-01-01").timestamp() * 1000)
    step = 4 * 60 * 60 * 1000
    rows = []
    for i in range(12):
        ot = base_ms + i * step
        rows.append([ot, "100", "101", "99", "100.5", "10", ot + step - 1,
                     "0", "0", "0", "0", "0"])
    seen = {}

    def fake_archive(symbol, interval, start_ms, end_ms, proxy=None, max_fill=2, market="spot"):
        seen["market"] = market
        seen["max_fill"] = max_fill
        return rows

    monkeypatch.setattr(intraday, "_get_archive_klines", fake_archive)
    df, src = futures_data.load_futures_klines(
        "BTCUSDT", "4h", "2024-01-01", tmp_path / "btcusdt_4h.csv"
    )
    assert src == "archive"
    assert len(df) == 12
    assert seen == {"market": "futures_um", "max_fill": None}
    cached, src2 = futures_data.load_futures_klines(
        "BTCUSDT", "4h", "2024-01-01", tmp_path / "btcusdt_4h.csv", cache_only=True
    )
    assert src2 == "cache"
    assert len(cached) == 12


def test_slice_equity_universe_preserves_active_mask():
    from marketzero.equities import slice_equity_universe, synthetic_equity_universe

    u = synthetic_equity_universe(["A", "B"], n_days=20, seed=3)
    u.active = np.ones((u.n_bars, u.n_assets), dtype=bool)
    u.active[10:, 1] = False
    out = slice_equity_universe(u, 5, 12)
    assert out.n_bars == 7
    assert out.active.shape == (7, 2)
    assert not out.active[-1, 1]
    assert out.dates[0] == u.dates[5]


def test_point_in_time_builder_marks_zero_volume_placeholders_inactive():
    from marketzero.pit_crypto import build_point_in_time_universe_from_frames

    idx = pd.date_range("2024-01-01", periods=4, freq="4h")
    frames = {}
    for sym, vols in {"A": [1.0, 1.0, 0.0, 0.0], "B": [1.0, 1.0, 1.0, 1.0]}.items():
        frames[sym] = pd.DataFrame({
            "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
            "volume": vols,
        }, index=idx)
    u = build_point_in_time_universe_from_frames(frames, "4h", source="test")
    assert u.active[:2, 0].all()
    assert not u.active[2:, 0].any()
    assert u.active[:, 1].all()


def test_funding_panel_reports_per_symbol_coverage(monkeypatch, tmp_path):
    from marketzero import futures_data

    def fake_load(*args, **kwargs):
        symbol = args[0]
        end = pd.Timestamp("2024-01-03") if symbol == "AAA" else pd.Timestamp("2024-01-02")
        return pd.DataFrame({
            "calc_time": [pd.Timestamp("2024-01-01"), end],
            "last_funding_rate": [0.001, 0.001],
        })

    monkeypatch.setattr(futures_data, "load_funding_rates", fake_load)
    dates = pd.date_range("2024-01-01", periods=3, freq="4h")
    panel, coverage = futures_data.load_funding_panel(
        ["AAA", "BBB"], dates, "4h", start="2024-01-01",
        cache_dir=tmp_path, cache_only=True, return_coverage=True,
    )
    assert panel.shape == (3, 2)
    assert coverage[0] > coverage[1]
    assert coverage[1] == int(pd.Timestamp("2024-01-02").value // 1_000_000)
