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
