import numpy as np

from scripts.train_lob_ssl_pilot import temporal_block_bootstrap_delta


def test_tiny_holdout_bootstrap_is_marked_insufficient_instead_of_crashing():
    out = temporal_block_bootstrap_delta(
        np.linspace(-0.01, 0.01, 8),
        np.linspace(0.0, 0.02, 8),
        np.linspace(0.01, 0.03, 8),
        np.arange(8) * 1000,
        17,
        rounds=5,
    )
    assert out["rounds"] == 0
    assert out["insufficient_holdout"] is True
    assert out["p05"] is None
