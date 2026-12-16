import numpy as np
import torch

import scripts.validate_binance_deeplob_sequence as seq


def synthetic_data(rows=90, features=49):
    rng = np.random.default_rng(3)
    return {
        "TESTUSDT": {
            "t": np.arange(rows, dtype=np.int64) * 500,
            "x": rng.normal(size=(rows, features)).astype(np.float32),
            "mid": np.linspace(100.0, 100.5, rows),
        }
    }


def test_make_sequences_uses_fixed_causal_window_and_horizon(monkeypatch):
    monkeypatch.setattr(seq, "SYMS", ["TESTUSDT"])
    monkeypatch.setattr(seq, "L", 20)
    monkeypatch.setattr(seq, "H", 20)
    monkeypatch.setattr(seq, "STRIDE", 25)
    monkeypatch.setattr(seq, "MAXGAP", 760)
    X, y, tt, ltt, sid, spr = seq.make_sequences(synthetic_data())
    assert X.shape[1:] == (20, 49)
    assert len(y) == 3
    assert tt.tolist() == [9500, 22000, 34500]
    assert ltt.tolist() == [19500, 32000, 44500]
    assert np.all(np.isfinite(y))


def test_deeplob_forward_shape():
    model = seq.DeepLOB(12)
    out = model(torch.zeros((4, 20, 12)))
    assert out.shape == (4,)


def test_parse_file_computes_spread_from_each_row_not_last_row(monkeypatch, tmp_path):
    import gzip, json
    monkeypatch.setattr(seq, "BASE", str(tmp_path))
    monkeypatch.setattr(seq, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(seq, "SYMS", ["TESTUSDT"])
    monkeypatch.setattr(seq, "LEVELS", 2)
    (tmp_path / "cache").mkdir()
    path = tmp_path / "binance_execution_stream_20260101_00.jsonl.gz"
    with gzip.open(path, "wt") as handle:
        for i in range(100):
            bb = 100.0 + i * 0.01
            aa = bb + (0.01 if i == 0 else 0.03)
            row = {
                "recv_unix": 1000.0 + i * 0.5,
                "stream": "testusdt@depth20@500ms",
                "symbol": "TESTUSDT",
                "data": {
                    "b": [[f"{bb:.2f}", "1"], [f"{bb - 0.01:.2f}", "2"]],
                    "a": [[f"{aa:.2f}", "1"], [f"{aa + 0.01:.2f}", "2"]],
                },
            }
            handle.write(json.dumps(row) + "\n")
    assert seq.parse_file("20260101_00") == ("20260101_00", "parsed")
    z = np.load(seq.cache_path("20260101_00"))
    x = z["s0_x"]
    spread_idx = 4 * 2 + 3
    assert abs(float(x[0, spread_idx]) - ((100.01 / 100.0 - 1) * 1e4)) < 1e-5
    assert float(x[1, spread_idx]) > float(x[0, spread_idx])


def test_write_prediction_archive_preserves_exact_path_and_never_overwrites(tmp_path):
    path = tmp_path / "predictions"
    written = seq.write_prediction_archive(path, values=np.array([1.0]))
    assert written == path
    assert path.exists()
    assert np.load(path)["values"].tolist() == [1.0]
    try:
        seq.write_prediction_archive(path, values=np.array([2.0]))
    except FileExistsError:
        pass
    else:
        raise AssertionError("prediction archive overwrite must fail closed")
    assert np.load(path)["values"].tolist() == [1.0]
