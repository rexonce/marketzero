"""Causal limit-order-book masked representation pilot.

Research constraints encoded here are deliberate: windows are event causal,
normalization is per window, masking removes whole price levels across time,
and validation compares a frozen pretrained encoder with the identical random
encoder before any trading interpretation is allowed.
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch
from torch import nn


def preprocessing_source_text() -> str:
    """Exact source of the window-building preprocessing implemented here."""
    import inspect
    return "\n".join(
        inspect.getsource(fn)
        for fn in (depth_snapshot_tensor, normalize_window, build_window_dataset)
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def depth_snapshot_tensor(bids: list[list[float]], asks: list[list[float]], max_levels: int) -> np.ndarray:
    """Return (2 * max_levels, 2): price offset bp and log quantity.

    Token order is bid levels best-to-deep followed by ask levels best-to-deep.
    Rows with incomplete visible depth are rejected by raising ValueError.
    """
    if len(bids) < max_levels or len(asks) < max_levels:
        raise ValueError("incomplete depth snapshot")
    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    if best_bid <= 0.0 or best_ask <= best_bid:
        raise ValueError("crossed or invalid top of book")
    mid = (best_bid + best_ask) / 2.0
    rows = []
    for price, qty in bids[:max_levels]:
        rows.append([(float(price) / mid - 1.0) * 10_000.0, math.log1p(float(qty))])
    for price, qty in asks[:max_levels]:
        rows.append([(float(price) / mid - 1.0) * 10_000.0, math.log1p(float(qty))])
    return np.asarray(rows, dtype=np.float32)


def normalize_window(window: np.ndarray) -> np.ndarray:
    """Per-window channel normalization, a critical anti-regime-transfer lever."""
    mean = window.mean(axis=(0, 1), keepdims=True)
    std = window.std(axis=(0, 1), keepdims=True)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 1e-8).any():
        raise ValueError("degenerate window normalization")
    return ((window - mean) / std).astype(np.float32)


def build_window_dataset(depth, symbols: list[str], window: int, stride: int, horizon: int, max_levels: int, max_window_span_ms: int, max_future_delay_ms: int) -> dict:
    """Build causal event windows and future mid labels from a depth DataFrame."""
    xs, returns, window_volatilities, future_volatilities, ends, starts_out, symbol_ids = [], [], [], [], [], [], []
    kept_symbols = []
    for symbol_idx, symbol in enumerate(symbols):
        frame = depth[depth.symbol == symbol].sort_values(["recv_ms", "time_ms"], kind="stable")
        if frame.empty:
            continue
        kept_symbols.append(symbol)
        tensors = []
        meta = []
        for row in frame.itertuples(index=False):
            try:
                tensor = depth_snapshot_tensor(row.bids, row.asks, max_levels)
            except ValueError:
                continue
            bid = float(row.bids[0][0])
            ask = float(row.asks[0][0])
            tensors.append(tensor)
            meta.append((int(row.time_ms), int(row.recv_ms), (bid + ask) / 2.0))
        n = len(tensors)
        last_start = n - window - horizon
        for start in range(0, last_start + 1, stride):
            end = start + window - 1
            future = end + horizon
            start_ms = meta[start][0]
            end_ms = meta[end][0]
            future_ms = meta[future][0]
            future_recv_ms = meta[future][1]
            end_recv_ms = meta[end][1]
            if (
                end_ms - start_ms > max_window_span_ms
                or future_ms - end_ms > max_future_delay_ms
                or future_recv_ms - end_recv_ms > max_future_delay_ms
            ):
                continue
            try:
                x = normalize_window(np.stack(tensors[start:end + 1], axis=0))
            except ValueError:
                continue
            current_mid = meta[end][2]
            future_mid = meta[future][2]
            if current_mid <= 0.0 or future_mid <= 0.0:
                continue
            def realized_volatility(first: int, last: int) -> float:
                mids = np.asarray([meta[pos][2] for pos in range(first, last + 1)], dtype=np.float64)
                if len(mids) < 2 or (mids <= 0.0).any():
                    return math.nan
                log_returns = np.diff(np.log(mids))
                return float(math.sqrt(float(np.sum(log_returns * log_returns))))
            window_volatility = realized_volatility(start, end)
            future_volatility = realized_volatility(end, future)
            if not math.isfinite(window_volatility) or not math.isfinite(future_volatility):
                continue
            xs.append(x)
            returns.append(math.log(future_mid / current_mid))
            window_volatilities.append(window_volatility)
            future_volatilities.append(future_volatility)
            ends.append(int(meta[end][1]))
            starts_out.append(int(meta[start][1]))
            symbol_ids.append(len(kept_symbols) - 1)
    if not xs:
        return {
            "x": np.empty((0, window, max_levels * 2, 2), dtype=np.float32),
            "future_log_return": np.empty((0,), dtype=np.float64),
            "window_realized_volatility": np.empty((0,), dtype=np.float64),
            "future_realized_volatility": np.empty((0,), dtype=np.float64),
            "end_ms": np.empty((0,), dtype=np.int64),
            "start_ms": np.empty((0,), dtype=np.int64),
            "symbol_id": np.empty((0,), dtype=np.int64),
            "symbols": np.asarray([], dtype="U32"),
        }
    return {
        "x": np.stack(xs).astype(np.float32),
        "future_log_return": np.asarray(returns, dtype=np.float64),
        "window_realized_volatility": np.asarray(window_volatilities, dtype=np.float64),
        "future_realized_volatility": np.asarray(future_volatilities, dtype=np.float64),
        "end_ms": np.asarray(ends, dtype=np.int64),
        "start_ms": np.asarray(starts_out, dtype=np.int64),
        "symbol_id": np.asarray(symbol_ids, dtype=np.int64),
        "symbols": np.asarray(kept_symbols, dtype="U32"),
    }


def chronological_masks(end_ms: np.ndarray, train_fraction: float = 0.7, purge_ms: int = 10_000, start_ms: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    if len(end_ms) < 10:
        raise ValueError("not enough windows for a chronological split")
    boundary = int(np.quantile(end_ms.astype(float), train_fraction))
    train = end_ms < boundary - purge_ms
    test = end_ms >= boundary
    if start_ms is not None:
        if len(start_ms) != len(end_ms):
            raise ValueError("start_ms and end_ms length mismatch")
        test &= start_ms >= boundary
    if train.sum() < 10 or test.sum() < 5:
        raise ValueError("chronological split is too small after purge")
    return train, test, boundary


def patchify(x: torch.Tensor, tube: int) -> torch.Tensor:
    """(B,T,L,C) -> (B,(T/tube)*L,tube*C), preserving level identity."""
    batch, steps, levels, channels = x.shape
    if steps % tube:
        raise ValueError("window must divide tube evenly")
    tubes = steps // tube
    return x.reshape(batch, tubes, tube, levels, channels).permute(0, 1, 3, 2, 4).reshape(batch, tubes * levels, tube * channels)


def normalize_visible(x: torch.Tensor, level_mask: torch.Tensor) -> torch.Tensor:
    """Normalize each window using only levels visible under the mask.

    Dataset-level normalization is affine. Recomputing mask-visible statistics
    here cancels that affine transform and prevents hidden target levels from
    leaking into visible tokens through the mean or standard deviation.
    """
    if x.ndim != 4 or level_mask.ndim != 2:
        raise ValueError("x must be (B,T,L,C) and level_mask (B,L)")
    visible = (~level_mask).to(dtype=x.dtype, device=x.device).unsqueeze(1).unsqueeze(-1)
    steps = x.shape[1]
    level_count = visible.sum(dim=(1, 2), keepdim=True) * float(steps)
    if bool((level_count <= 0).any()):
        raise ValueError("at least one level must remain visible")
    mean = (x * visible).sum(dim=(1, 2), keepdim=True) / level_count
    variance = (((x - mean) * visible) ** 2).sum(dim=(1, 2), keepdim=True) / level_count
    std = torch.sqrt(variance)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return (x - mean) / std


class TubeMaskEncoder(nn.Module):
    """Small bidirectional masked-prediction encoder for depth tubelets."""

    def __init__(self, window: int, levels: int, channels: int, tube: int, width: int = 96, depth: int = 3, heads: int = 4):
        super().__init__()
        if heads and width % heads:
            raise ValueError("width must divide heads")
        self.window = int(window)
        self.levels = int(levels)
        self.channels = int(channels)
        self.tube = int(tube)
        self.patch_dim = int(tube * channels)
        self.token_count = int((window // tube) * levels)
        self.patch = nn.Linear(self.patch_dim, width)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.pos = nn.Parameter(torch.randn(self.token_count, width) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=width, nhead=heads, dim_feedforward=width * 3, batch_first=True, dropout=0.0, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.head = nn.Linear(width, self.patch_dim)
        self.norm = nn.LayerNorm(width)

    def level_mask_matrix(self, batch: int, ratio: float, device: torch.device) -> torch.Tensor:
        count = max(1, min(self.levels - 1, int(round(self.levels * ratio))))
        noise = torch.rand(batch, self.levels, device=device)
        order = noise.argsort(dim=1)
        levels = torch.zeros(batch, self.levels, dtype=torch.bool, device=device)
        levels.scatter_(1, order[:, :count], True)
        return levels

    def level_mask(self, batch: int, ratio: float, device: torch.device) -> torch.Tensor:
        tubes = self.window // self.tube
        levels = self.level_mask_matrix(batch, ratio, device)
        return levels.unsqueeze(1).expand(batch, tubes, self.levels).reshape(batch, self.token_count)

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.4):
        levels = self.level_mask_matrix(x.shape[0], mask_ratio, x.device)
        normalized = normalize_visible(x, levels)
        patches = patchify(normalized, self.tube)
        tubes = self.window // self.tube
        mask = levels.unsqueeze(1).expand(x.shape[0], tubes, self.levels).reshape(x.shape[0], self.token_count)
        embedded = self.patch(patches)
        embedded = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(embedded), embedded)
        hidden = self.norm(self.encoder(embedded + self.pos))
        prediction = self.head(hidden)
        return prediction, patches, mask, hidden

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        visible_all = torch.zeros(x.shape[0], self.levels, dtype=torch.bool, device=x.device)
        patches = patchify(normalize_visible(x, visible_all), self.tube)
        hidden = self.norm(self.encoder(self.patch(patches) + self.pos))
        # VOMA-style frozen readout: mean pooling alone can hide token-scale
        # dispersion even when the representation encodes it.
        return torch.cat([hidden.mean(dim=1), hidden.std(dim=1, unbiased=False)], dim=1)


def masked_loss(model: TubeMaskEncoder, x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    prediction, patches, mask, _ = model(x, mask_ratio=mask_ratio)
    if not mask.any():
        raise ValueError("mask is empty")
    return torch.mean((prediction[mask] - patches[mask]) ** 2)


def interpolation_masked_baseline(x: np.ndarray, mask_ratio: float, seed: int) -> dict:
    """Same-time adjacent-level interpolation baseline under whole-level masks.

    This is a necessary triviality control: price coordinates can often be inferred
    almost exactly from neighboring visible levels, so a low masked loss alone is
    not evidence of useful representation learning.
    """
    if x.ndim != 4:
        raise ValueError("x must be (N,T,L,C)")
    n, _, levels, channels = x.shape
    count = max(1, min(levels - 1, int(round(levels * mask_ratio))))
    rng = np.random.default_rng(seed)
    level_masks = np.zeros((n, levels), dtype=bool)
    for row in range(n):
        level_masks[row, np.argsort(rng.random(levels))[:count]] = True
    work = np.empty_like(x, dtype=np.float64)
    for row in range(n):
        visible_rows = x[row, :, ~level_masks[row], :]
        mean = visible_rows.mean(axis=(0, 1), keepdims=True)
        std = visible_rows.std(axis=(0, 1), keepdims=True)
        work[row] = (x[row] - mean) / np.maximum(std, 1e-6)
    errors = []
    for row in range(n):
        visible = np.flatnonzero(~level_masks[row])
        for level in np.flatnonzero(level_masks[row]):
            lower = visible[visible < level]
            upper = visible[visible > level]
            if len(lower) and len(upper):
                lo = int(lower[-1])
                hi = int(upper[0])
                weight = (level - lo) / (hi - lo)
                pred = (1.0 - weight) * work[row, :, lo, :] + weight * work[row, :, hi, :]
            elif len(lower):
                pred = work[row, :, int(lower[-1]), :]
            else:
                pred = work[row, :, int(upper[0]), :]
            errors.append((pred - work[row, :, level, :]) ** 2)
    if not errors:
        raise ValueError("mask is empty")
    err = np.concatenate(errors, axis=0)
    return {
        "masked_mse": float(err.mean()),
        "price_offset_mse": float(err[:, 0].mean()),
        "quantity_mse": float(err[:, 1].mean()) if channels > 1 else None,
        "masked_level_predictions": int(len(errors)),
    }


def evaluate_masked_loss(model: TubeMaskEncoder, x: np.ndarray, mask_ratio: float, device: torch.device, seed: int, batch_size: int = 128) -> float:
    """Deterministic frozen masked reconstruction loss for validation comparisons."""
    model.to(device)
    was_training = model.training
    model.eval()
    torch.manual_seed(seed)
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
            loss = masked_loss(model, batch, mask_ratio)
            n = len(batch)
            total += float(loss.cpu()) * n
            count += n
    if was_training:
        model.train()
    return total / max(1, count)


def train_masked_encoder(model: TubeMaskEncoder, x_train: np.ndarray, epochs: int, batch_size: int, lr: float, mask_ratio: float, device: torch.device) -> list[dict]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    indices = np.arange(len(x_train))
    history = []
    for epoch in range(1, int(epochs) + 1):
        np.random.shuffle(indices)
        losses = []
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            x = torch.as_tensor(x_train[batch_idx], dtype=torch.float32, device=device)
            loss = masked_loss(model, x, mask_ratio)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "train_masked_mse": float(np.mean(losses)), "batches": len(losses)})
    return history


@torch.no_grad()
def encode_batches(model: TubeMaskEncoder, x: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(x), batch_size):
        batch = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
        out.append(model.encode(batch).detach().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.empty((0, 0), dtype=np.float32)
