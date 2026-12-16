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
    X, y, tt, sid, spr = seq.make_sequences(synthetic_data())
    assert X.shape[1:] == (20, 49)
    assert len(y) == 3
    assert tt.tolist() == [9500, 22000, 34500]
    assert np.all(np.isfinite(y))


def test_deeplob_forward_shape():
    model = seq.DeepLOB(12)
    out = model(torch.zeros((4, 20, 12)))
    assert out.shape == (4,)
