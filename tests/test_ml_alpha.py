import numpy as np

from marketzero.alpha_search import TERMINALS
from marketzero.equities import synthetic_equity_universe
from marketzero.ml_alpha import (
    active_age,
    build_ml_alpha_features,
    collect_ml_rows,
    forward_residual_returns,
    masked_signal_weights,
)


def test_ml_alpha_features_and_labels_respect_active_mask():
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=80, seed=5)
    active = np.ones_like(u.close, dtype=bool)
    active[:20, 0] = False
    active[50:, 1] = False
    u.active = active
    feats, ages = build_ml_alpha_features(u)
    labels, valid = forward_residual_returns(u)
    assert feats.shape[:2] == u.close.shape
    assert feats.shape[2] > 10
    assert np.isnan(feats[10, 0, :len(TERMINALS)]).all()
    assert ages[19, 0] == 0
    assert ages[20, 0] == 1
    assert not valid[10, 0]
    assert not valid[49, 1] or not valid[50, 1]


def test_ml_row_collection_requires_warmup_and_masked_weights_exclude_inactive():
    u = synthetic_equity_universe(["A", "B", "C", "D", "E"], n_days=60, seed=6)
    active = np.ones_like(u.close, dtype=bool)
    active[:15, 0] = False
    active[30, 0] = False
    u.active = active
    feats, ages = build_ml_alpha_features(u)
    labels, valid = forward_residual_returns(u)
    X, y = collect_ml_rows(feats, labels, valid, ages, 0, 55, warmup_bars=20)
    assert len(X) == len(y)
    assert len(X) > 0
    signal = np.full_like(u.close, np.nan, dtype=np.float64)
    signal[30] = np.array([10.0, 1.0, 0.0, -1.0, -2.0])
    w = masked_signal_weights(signal, active, max_weight=1.0, max_gross=1.0)
    assert w[30, 0] == 0.0
    assert np.isclose(np.abs(w[30]).sum(), 1.0)
    assert np.isfinite(w[30]).all()


def test_masked_signal_caps_preserve_long_short_balance():
    active = np.ones((1, 5), dtype=bool)
    signal = np.array([[np.nan, -2.0, -1.0, 1.0, 2.0]])
    active[0, 0] = False
    w = masked_signal_weights(signal, active, max_weight=0.2, max_gross=1.0)[0]
    long_gross = w[w > 0].sum()
    short_gross = -w[w < 0].sum()
    assert np.isclose(long_gross, short_gross)
    assert abs(w.sum()) < 1e-10
    assert np.max(np.abs(w)) <= 0.2 + 1e-12
    assert w[0] == 0.0
