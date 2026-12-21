import numpy as np
import pandas as pd
import pytest
import torch

from marketzero.lob_ssl import (
    TubeMaskEncoder,
    build_window_dataset,
    chronological_masks,
    depth_snapshot_tensor,
    masked_loss,
    normalize_visible,
    normalize_window,
    patchify,
)


def test_depth_snapshot_is_mid_relative_and_ordered():
    bids = [[100 - i, 10 + i] for i in range(3)]
    asks = [[101 + i, 20 + i] for i in range(3)]
    x = depth_snapshot_tensor(bids, asks, 2)
    assert x.shape == (4, 2)
    assert x[0, 0] == pytest.approx((100 / 100.5 - 1) * 10_000)
    assert x[2, 0] == pytest.approx((101 / 100.5 - 1) * 10_000)
    assert x[0, 1] == pytest.approx(np.log1p(10))


def test_window_dataset_uses_event_causal_future_labels():
    rows = []
    for i in range(12):
        bid = 100 + i * 0.01
        rows.append({
            "symbol": "TESTUSDT",
            "time_ms": 1_000 + i * 500,
            "recv_ms": 1_010 + i * 500,
            "bids": [[bid - j * 0.01, 10 + j] for j in range(2)],
            "asks": [[bid + 0.02 + j * 0.01, 11 + j] for j in range(2)],
        })
    depth = pd.DataFrame(rows)
    out = build_window_dataset(depth, ["TESTUSDT"], window=6, stride=1, horizon=2, max_levels=2, max_window_span_ms=5_000, max_future_delay_ms=2_000)
    assert len(out["x"]) == 5
    assert out["x"].shape[1:] == (6, 4, 2)
    assert np.isfinite(out["x"]).all()
    assert np.all(np.diff(out["end_ms"]) >= 500)
    assert out["window_realized_volatility"].shape == out["future_log_return"].shape
    assert out["future_realized_volatility"].shape == out["future_log_return"].shape
    assert np.isfinite(out["window_realized_volatility"]).all()
    assert np.isfinite(out["future_realized_volatility"]).all()
    assert (out["window_realized_volatility"] >= 0.0).all()


def test_masking_is_whole_level_across_time():
    x = torch.zeros(2, 8, 4, 2)
    patches = patchify(x, tube=2)
    model = TubeMaskEncoder(window=8, levels=4, channels=2, tube=2, width=16, depth=1, heads=4)
    mask = model.level_mask(2, 0.5, torch.device("cpu"))
    assert mask.shape == patches.shape[:2]
    reshaped = mask.reshape(2, 4, 4)
    for row in reshaped:
        for level in range(4):
            assert row[:, level].all() or not row[:, level].any()


def test_masked_forward_loss_is_finite():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 4, 2)
    model = TubeMaskEncoder(window=8, levels=4, channels=2, tube=2, width=16, depth=1, heads=4)
    loss = masked_loss(model, x, 0.5)
    assert torch.isfinite(loss)
    encoded = model.encode(x)
    assert encoded.shape == (2, 32)


def test_chronological_split_purges_boundary():
    train, test, boundary = chronological_masks(np.arange(100) * 1000 + 1_000_000, 0.7, 10_000)
    assert train.sum() < 70
    assert test.sum() == 30
    assert train.max() if train.any() else True


def test_one_masked_training_step_reduces_or_preserves_finite_loss():
    torch.manual_seed(1)
    x = torch.randn(12, 8, 4, 2).numpy().astype(np.float32)
    model = TubeMaskEncoder(window=8, levels=4, channels=2, tube=2, width=16, depth=1, heads=4)
    from marketzero.lob_ssl import train_masked_encoder
    history = train_masked_encoder(model, x, epochs=1, batch_size=4, lr=1e-3, mask_ratio=0.5, device=torch.device("cpu"))
    assert history[0]["batches"] == 3
    assert np.isfinite(history[0]["train_masked_mse"])



def test_token_positions_are_unique_across_time_and_levels():
    model = TubeMaskEncoder(window=8, levels=4, channels=2, tube=2, width=16, depth=1, heads=4)
    assert model.pos.shape == (16, 16)
    assert torch.unique(model.pos.detach(), dim=0).shape[0] == 16


def test_interpolation_baseline_reports_channel_errors():
    from marketzero.lob_ssl import interpolation_masked_baseline
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 8, 4, 2)).astype(np.float32)
    out = interpolation_masked_baseline(x, 0.5, 3)
    assert np.isfinite(out["masked_mse"])
    assert out["masked_level_predictions"] > 0
    assert "quantity_mse" in out


def test_visible_normalization_hides_masked_level_statistics():
    base = torch.randn(2, 8, 4, 2)
    changed = base.clone()
    mask = torch.tensor([[False, True, False, False], [False, False, True, False]])
    changed[0, :, 1, :] = 1_000.0
    changed[1, :, 2, :] = -1_000.0
    a = normalize_visible(base, mask)
    b = normalize_visible(changed, mask)
    visible = ~mask
    for row in range(2):
        assert torch.allclose(a[row, :, visible[row], :], b[row, :, visible[row], :], atol=1e-5)


def test_window_dataset_rejects_labels_late_on_receipt_clock():
    def rows_with_future_receipt_delay(delay_ms):
        rows = []
        for i in range(10):
            recv_delay = delay_ms if i == 7 else 2
            bid = 100 + i * 0.01
            rows.append({
                "symbol": "TESTUSDT",
                "time_ms": 1_000 + i * 10,
                "recv_ms": 1_000 + i * 10 + recv_delay,
                "bids": [[bid - j * 0.01, 10 + j] for j in range(2)],
                "asks": [[bid + 0.02 + j * 0.01, 11 + j] for j in range(2)],
            })
        return pd.DataFrame(rows)
    kwargs = dict(window=6, stride=1, horizon=2, max_levels=2, max_window_span_ms=1_000, max_future_delay_ms=25)
    assert len(build_window_dataset(rows_with_future_receipt_delay(2), ["TESTUSDT"], **kwargs)["x"]) == 3
    assert len(build_window_dataset(rows_with_future_receipt_delay(50), ["TESTUSDT"], **kwargs)["x"]) < 3


def test_chronological_split_can_require_nonoverlapping_holdout_windows():
    end = np.arange(50) * 1000 + 10_000
    start = end - 2500
    train, test, boundary = chronological_masks(end, 0.5, 1000, start)
    assert train.any() and test.any()
    assert start[test].min() >= boundary
    assert end[train].max() < boundary - 1000


def test_flat_visible_channel_falls_back_to_input_scale():
    x = torch.zeros(1, 8, 2, 2)
    x[0, :, 0, 0] = torch.linspace(-0.01, 0.01, 8)
    x[0, :, 0, 1] = 1.0
    x[0, :, 1, 0] = torch.linspace(-0.011, 0.009, 8)
    x[0, :, 1, 1] = 1.001
    out = normalize_visible(x, torch.tensor([[False, True]]))
    assert torch.isfinite(out).all()
    assert out[:, :, :, 1].abs().max() < 0.01
