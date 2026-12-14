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
