"""Point-in-time machine-learned cross-sectional alpha baseline.

This is deliberately a research baseline, not a promotion gate: shallow gradient
boosting is trained only on past bars in each walk-forward fold, inactive assets
are excluded, and warm-up prevents post-listing/relisting placeholder history
from becoming a signal. Positive results still require full execution realism
and nested validation before they mean anything economically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .alpha_search import TERMINALS, extract_base_panels
from .equities import EquityUniverse

# ret20/dvol20-style terminals need the current bar plus 20 prior active bars.
# A 20-bar age still includes the inactive placeholder immediately before relisting.
MIN_FEATURE_WARMUP_BARS = 21

MARKET_FEATURE_NAMES: tuple[str, ...] = (
    "mkt_ret1", "mkt_ret5", "mkt_ret20", "mkt_vol20", "cs_disp", "cs_breadth20",
)
FEATURE_NAMES: tuple[str, ...] = tuple(f"csz_{x}" for x in TERMINALS) + MARKET_FEATURE_NAMES


def active_age(active: np.ndarray) -> np.ndarray:
    """Consecutive active-bar count for every `(t, asset)` cell."""
    age = np.zeros_like(active, dtype=np.int32)
    for t in range(active.shape[0]):
        if t:
            age[t] = np.where(active[t], age[t - 1] + 1, 0)
        else:
            age[t] = active[t].astype(np.int32)
    return age


def _masked_z(x: np.ndarray, active: np.ndarray) -> np.ndarray:
    count = np.maximum(active.sum(axis=1, keepdims=True), 1)
    xa = np.where(active, x, 0.0)
    mu = xa.sum(axis=1, keepdims=True) / count
    var = (np.where(active, (x - mu) ** 2, 0.0).sum(axis=1, keepdims=True) / count)
    sd = np.maximum(np.sqrt(var), 1e-8)
    return np.where(active, np.clip((x - mu) / sd, -5.0, 5.0), np.nan)


def build_ml_alpha_features(universe: EquityUniverse) -> tuple[np.ndarray, np.ndarray]:
    """Return causal `(T,N,F)` features and the consecutive-active age mask input."""
    panels = extract_base_panels(universe)
    c2c = universe.close_to_close_ret
    active = universe.active if universe.active is not None else np.ones_like(c2c, dtype=bool)
    active = active.astype(bool)
    count = np.maximum(active.sum(axis=1), 1)
    cols = [_masked_z(panels[name], active) for name in TERMINALS]

    mkt1 = np.where(active, c2c, 0.0).sum(axis=1) / count
    ret5 = pd.Series(mkt1).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float64)
    ret20 = pd.Series(mkt1).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float64)
    vol20 = pd.Series(mkt1).rolling(20, min_periods=2).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    xc = np.where(active, c2c - mkt1[:, None], 0.0)
    disp = np.sqrt((xc ** 2).sum(axis=1) / count)
    breadth = ((panels["ret20"] > 0.0) & active).sum(axis=1) / count - 0.5
    market = np.stack([mkt1, ret5, ret20, vol20, disp, breadth], axis=1)
    market = np.clip(np.nan_to_num(market, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    market_cols = [np.repeat(market[:, k:k + 1], universe.n_assets, axis=1) for k in range(market.shape[1])]
    feats = np.stack(cols + market_cols, axis=2).astype(np.float32)
    return feats, active_age(active)


def build_funding_features(funding_rates: np.ndarray, active: np.ndarray, *, bars_per_day: int = 6) -> np.ndarray:
    """Lagged causal funding-context features `(T,N,3)`.

    Realized settlement rates are shifted by one bar before use: the archive only
    proves a rate was public at settlement time, so the current bar's settlement is
    not assumed to be available for a same-close decision. Rolling sums use 4h-bar
    units and naturally handle sparse funding settlements.
    """
    fr = np.asarray(funding_rates, dtype=np.float64)
    active = active.astype(bool)
    if fr.shape != active.shape:
        raise ValueError("funding rates and active mask shape mismatch")
    lagged = np.vstack([np.zeros((1, fr.shape[1])), fr[:-1]])
    cols = []
    bars_per_day = max(1, int(bars_per_day))
    for window in (1, bars_per_day, 3 * bars_per_day):
        if window == 1:
            x = lagged.copy()
        else:
            x = pd.DataFrame(lagged).rolling(window, min_periods=1).sum().to_numpy(dtype=np.float64)
        cols.append(_masked_z(x, active))
    return np.stack(cols, axis=2).astype(np.float32)


def forward_residual_returns(
    universe: EquityUniverse,
    horizon: int = 1,
    funding_rates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward active-universe residual log returns as training labels.

    The label at decision bar `t` is the cumulative close-to-close return over
    bars `t+1..t+horizon`, demeaned across assets that remain active throughout
    that outcome window. Requiring continuous activity is conservative: it keeps
    delisting/suspension artifacts out of the supervised baseline until the
    execution model can represent them honestly.
    """
    horizon = max(1, int(horizon))
    c2c = universe.close_to_close_ret
    active = universe.active if universe.active is not None else np.ones_like(c2c, dtype=bool)
    if funding_rates is not None and np.asarray(funding_rates).shape != c2c.shape:
        raise ValueError("funding rates and close-to-close returns shape mismatch")
    T, N = c2c.shape
    y = np.full((T, N), np.nan, dtype=np.float64)
    valid = np.zeros((T, N), dtype=bool)
    for t in range(T - horizon):
        ok = active[t].copy()
        for k in range(1, horizon + 1):
            ok &= active[t + k]
        fut = c2c[t + 1:t + horizon + 1]
        ok &= np.isfinite(fut).all(axis=0)
        if ok.sum() < 4:
            continue
        r = fut.sum(axis=0)
        if funding_rates is not None:
            # Positive funding is paid by longs and received by shorts. A long-asset
            # alpha label therefore subtracts the funding events inside the forward
            # holding window; events at the decision close itself remain outside it.
            r = r - np.asarray(funding_rates, dtype=np.float64)[t + 1:t + horizon + 1].sum(axis=0)
        resid = r - r[ok].mean()
        y[t, ok] = resid[ok]
        valid[t, ok] = True
    return y, valid


def collect_ml_rows(
    features: np.ndarray,
    labels: np.ndarray,
    label_valid: np.ndarray,
    ages: np.ndarray,
    start: int,
    end: int,
    *,
    warmup_bars: int = MIN_FEATURE_WARMUP_BARS,
    label_horizon: int = 1,
    return_times: bool = False,
):
    warmup_bars = max(int(warmup_bars), MIN_FEATURE_WARMUP_BARS)
    label_horizon = max(1, int(label_horizon))
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    t_rows: list[int] = []
    end = min(end, features.shape[0])
    for t in range(max(0, start), end):
        # Never train on a label whose outcome extends beyond the caller's
        # causal data boundary, even when that boundary precedes a purge window.
        if t + label_horizon >= end:
            break
        ok = label_valid[t] & (ages[t] >= warmup_bars) & np.isfinite(features[t]).all(axis=1) & np.isfinite(labels[t])
        if not np.any(ok):
            continue
        x_rows.append(features[t, ok])
        y_rows.extend(labels[t, ok].tolist())
        t_rows.extend([t] * int(ok.sum()))
    if not x_rows:
        empty_x = np.zeros((0, features.shape[2]))
        empty_y = np.zeros(0)
        if return_times:
            return empty_x, empty_y, np.zeros(0, dtype=np.int64)
        return empty_x, empty_y
    X = np.concatenate(x_rows, axis=0)
    y = np.asarray(y_rows, dtype=np.float64)
    if return_times:
        return X, y, np.asarray(t_rows, dtype=np.int64)
    return X, y


def fit_ml_alpha(X: np.ndarray, y: np.ndarray, *, seed: int = 42, max_iter: int = 100):
    from sklearn.ensemble import HistGradientBoostingRegressor

    if len(X) < 1000:
        raise ValueError("too few point-in-time rows for ML alpha baseline")
    model = HistGradientBoostingRegressor(
        max_iter=int(max_iter), learning_rate=0.06, max_depth=3,
        l2_regularization=1.0, random_state=int(seed),
    )
    model.fit(X, y)
    return model


class TorchMLPRegressor:
    """Small torch regressor with train-only feature/target standardization."""

    def __init__(self, net, x_mean: np.ndarray, x_std: np.ndarray,
                 y_mean: float, y_std: float, device: str,
                 train_end_time: int | None = None,
                 validation_start_time: int | None = None):
        self.net = net
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.asarray(x_std, dtype=np.float32)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)
        self.device = device
        self.train_end_time = train_end_time
        self.validation_start_time = validation_start_time

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        x = (np.asarray(X, dtype=np.float32) - self.x_mean) / self.x_std
        with torch.no_grad():
            z = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            y = self.net(z).detach().cpu().numpy().reshape(-1)
        return y * self.y_std + self.y_mean


def fit_torch_mlp_alpha(X: np.ndarray, y: np.ndarray, *, seed: int = 42,
                        max_epochs: int = 100, device: str | None = None,
                        hidden_sizes: tuple[int, int] = (64, 32),
                        row_times: np.ndarray | None = None,
                        label_horizon: int = 1) -> TorchMLPRegressor:
    """Fit a small nonlinear cross-sectional model without future information.

    Standardization uses only rows used for gradient descent. Early stopping uses
    a later time segment, with a label-horizon purge so no realized return bar is
    shared between training and validation rows.
    """
    import torch

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if len(X) < 1000:
        raise ValueError("too few point-in-time rows for ML alpha baseline")
    torch.manual_seed(int(seed))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if row_times is None:
        row_times = np.arange(len(X), dtype=np.int64)
    row_times = np.asarray(row_times, dtype=np.int64)
    if len(row_times) != len(X):
        raise ValueError("row_times length must match X")
    unique_times = np.unique(row_times)
    if len(unique_times) < 4:
        raise ValueError("too few distinct training times for torch alpha validation")
    horizon = max(1, int(label_horizon))
    desired = min(len(unique_times) - 2, max(1, int(len(unique_times) * 0.85)))
    candidates = sorted(
        range(1, len(unique_times) - 1),
        key=lambda i: (abs(i - desired), -i),
    )
    val_time = None
    train_mask = val_mask = None
    for idx in candidates:
        candidate_time = int(unique_times[idx])
        candidate_train = row_times + horizon <= candidate_time
        candidate_val = row_times >= candidate_time
        if candidate_train.sum() >= 100 and candidate_val.sum() >= 10:
            val_time = candidate_time
            train_mask = candidate_train
            val_mask = candidate_val
            break
    if val_time is None:
        raise ValueError("too few non-overlapping torch train/validation rows")

    # Fit scalers only on rows used for gradient descent. In particular, the
    # early-stopping rows must not influence target clipping or normalization.
    x_mean = X[train_mask].mean(axis=0)
    x_std = X[train_mask].std(axis=0)
    x_std = np.where(x_std > 1e-8, x_std, 1.0).astype(np.float32)
    y_mean = float(y[train_mask].mean())
    y_std = float(max(y[train_mask].std(), 1e-8))
    xz = (X - x_mean) / x_std
    yz = np.clip((y - y_mean) / y_std, -5.0, 5.0).astype(np.float32)

    x_train = torch.as_tensor(xz[train_mask], dtype=torch.float32, device=device)
    y_train = torch.as_tensor(yz[train_mask], dtype=torch.float32, device=device)
    x_val = torch.as_tensor(xz[val_mask], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(yz[val_mask], dtype=torch.float32, device=device)

    widths = [X.shape[1], int(hidden_sizes[0]), int(hidden_sizes[1]), 1]
    layers = []
    for i in range(len(widths) - 1):
        layers.append(torch.nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(torch.nn.GELU())
    net = torch.nn.Sequential(*layers).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = torch.nn.HuberLoss(delta=1.0)
    batch = min(4096, len(x_train))
    best_val = float("inf")
    best_state = None
    stale = 0
    epochs = max(1, int(max_epochs))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x_train), device=device)
        for start in range(0, len(x_train), batch):
            idx = perm[start:start + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x_train[idx]).squeeze(-1), y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net(x_val).squeeze(-1), y_val).item())
        if val < best_val - 1e-6:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 15:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return TorchMLPRegressor(
        net, x_mean, x_std, y_mean, y_std, device,
        train_end_time=int(row_times[train_mask].max()),
        validation_start_time=val_time,
    )


def predict_masked_signal(model, features: np.ndarray, ages: np.ndarray, active: np.ndarray,
                          *, warmup_bars: int = MIN_FEATURE_WARMUP_BARS,
                          start: int = 0, end: int | None = None) -> np.ndarray:
    warmup_bars = max(int(warmup_bars), MIN_FEATURE_WARMUP_BARS)
    T, N, _ = features.shape
    end = T if end is None else min(int(end), T)
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(max(0, int(start)), end):
        ok = active[t] & (ages[t] >= warmup_bars) & np.isfinite(features[t]).all(axis=1)
        if ok.sum() >= 4:
            out[t, ok] = model.predict(features[t, ok])
    return out


def causal_smooth_masked_signal(signal: np.ndarray, active: np.ndarray, span: float) -> np.ndarray:
    """Causal per-asset EMA that resets whenever an asset is inactive."""
    if span <= 1.0:
        return signal.copy()
    alpha = 2.0 / (float(span) + 1.0)
    out = np.full_like(signal, np.nan, dtype=np.float64)
    state = np.zeros(signal.shape[1], dtype=np.float64)
    has_state = np.zeros(signal.shape[1], dtype=bool)
    for t in range(signal.shape[0]):
        ok = active[t] & np.isfinite(signal[t])
        cur = signal[t]
        new_state = np.where(has_state & ok, alpha * cur + (1.0 - alpha) * state, cur)
        out[t, ok] = new_state[ok]
        state = np.where(ok, new_state, state)
        has_state = ok | (has_state & active[t])
        has_state[~active[t]] = False
    return out


def _cap_side_balanced(w: np.ndarray, max_weight: float) -> np.ndarray:
    """Clip positions while preserving long-side and short-side gross exposure.

    Plain per-position clipping can remove more gross from one side than the
    other, accidentally turning a dollar-neutral alpha portfolio into a market
    beta bet. This water-fills clipped excess within the same side whenever
    enough active slots exist; if the cap makes the original side gross
    impossible, both sides are reduced only to their feasible exposure.
    """
    w = np.asarray(w, dtype=np.float64)
    out = np.zeros_like(w)
    if max_weight <= 0.0:
        return out
    for sign in (1.0, -1.0):
        idx = np.flatnonzero(w * sign > 0.0)
        if len(idx) == 0:
            continue
        x = np.abs(w[idx]).astype(np.float64)
        target = float(x.sum())
        feasible = min(target, float(max_weight) * len(idx))
        for _ in range(100):
            over = x > max_weight + 1e-14
            if not np.any(over):
                break
            excess = float((x[over] - max_weight).sum())
            x[over] = max_weight
            under = ~over
            room = np.maximum(max_weight - x[under], 0.0)
            room_sum = float(room.sum())
            if excess <= 1e-14 or room_sum <= 1e-14:
                break
            x[under] += excess * room / room_sum
        x = np.minimum(x, max_weight)
        xsum = float(x.sum())
        if xsum > 1e-14:
            x *= feasible / xsum
        out[idx] = sign * x
    long_gross = float(out[out > 0.0].sum())
    short_gross = float(-out[out < 0.0].sum())
    side_gross = min(long_gross, short_gross)
    if long_gross > 1e-14:
        out[out > 0.0] *= side_gross / long_gross
    if short_gross > 1e-14:
        out[out < 0.0] *= side_gross / short_gross
    return out


def masked_signal_weights(signal: np.ndarray, active: np.ndarray,
                          *, max_weight: float = 0.20, max_gross: float = 1.0,
                          quantile: float | None = None) -> np.ndarray:
    """Unit-gross dollar-neutral weights using only finite active predictions.

    With `quantile`, hold equal-weight top/bottom fractiles rather than every
    proportional z-score. This usually lowers noise-driven turnover and closer
    matches implementable cross-sectional alpha portfolios.
    """
    T, N = signal.shape
    out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        ok = active[t] & np.isfinite(signal[t])
        if ok.sum() < 4:
            continue
        s = signal[t, ok]
        w = np.zeros(N, dtype=np.float64)
        if quantile is not None:
            q = min(max(float(quantile), 0.0), 0.5)
            k = max(1, int(np.floor(float(ok.sum()) * q)))
            idx_ok = np.flatnonzero(ok)
            order = idx_ok[np.argsort(s)]
            if len(order) >= 2 * k:
                short_idx = order[:k]
                long_idx = order[-k:]
                w[long_idx] = 0.5 / k
                w[short_idx] = -0.5 / k
        else:
            z = s - s.mean()
            den = np.abs(z).sum()
            if den <= 1e-12:
                continue
            w[ok] = z / den
        w = _cap_side_balanced(w, max_weight=max_weight)
        gross = float(np.abs(w).sum())
        if gross > max_gross > 0.0:
            w *= max_gross / gross
        w[~ok] = 0.0
        out[t] = w
    return out


def hysteresis_quantile_weights(signal: np.ndarray, active: np.ndarray,
                                *, entry_quantile: float = 0.25,
                                exit_quantile: float = 0.40,
                                max_weight: float = 0.20,
                                max_gross: float = 1.0,
                                initial_bar: int = 0) -> np.ndarray:
    """Causal top/bottom fractile weights with rank hysteresis.

    Holdings are kept until they leave the wider exit fractile, then vacancies
    are filled with the strongest current entry-fractile names. This uses only
    the current signal and previous holdings, but avoids paying turnover for
    small rank reshuffles inside the portfolio.
    """
    T, N = signal.shape
    weights = np.zeros((T, N), dtype=np.float64)
    longs: set[int] = set()
    shorts: set[int] = set()
    entry_q = min(max(float(entry_quantile), 0.0), 0.5)
    exit_q = min(max(float(exit_quantile), entry_q), 0.5)
    initial_bar = max(0, int(initial_bar))

    for t in range(T):
        if t < initial_bar:
            continue
        ok = active[t] & np.isfinite(signal[t])
        n_ok = int(ok.sum())
        if n_ok >= 4:
            k = max(1, int(np.floor(n_ok * entry_q)))
            exit_k = max(k, int(np.floor(n_ok * exit_q)))
            idx_ok = np.flatnonzero(ok)
            order = idx_ok[np.argsort(signal[t, ok])]
            top_entry = set(int(i) for i in order[-k:])
            bottom_entry = set(int(i) for i in order[:k])
            top_exit = set(int(i) for i in order[-exit_k:])
            bottom_exit = set(int(i) for i in order[:exit_k])

            longs = {i for i in longs if i in top_exit and i not in bottom_entry}
            shorts = {i for i in shorts if i in bottom_exit and i not in top_entry}
            for i in sorted(top_entry, key=lambda j: float(signal[t, j]), reverse=True):
                if len(longs) >= k:
                    break
                if i not in shorts:
                    longs.add(i)
            for i in sorted(bottom_entry, key=lambda j: float(signal[t, j])):
                if len(shorts) >= k:
                    break
                if i not in longs:
                    shorts.add(i)

            w = np.zeros(N, dtype=np.float64)
            if longs:
                w[list(longs)] = 0.5 / len(longs)
            if shorts:
                w[list(shorts)] = -0.5 / len(shorts)
            gross = np.abs(w).sum()
            if gross > max_gross > 0.0:
                w *= max_gross / gross
            weights[t] = _cap_side_balanced(w, max_weight=max_weight)
    return weights


def evaluate_masked_weights(weights: np.ndarray, universe: EquityUniverse,
                            start: int, end: int,
                            *, fee_rate: float, slippage_rate: float,
                            short_borrow_rate: float, bars_per_year: int,
                            rebalance_band: float = 0.0,
                            rebalance_every: int = 1,
                            funding_rates: np.ndarray | None = None,
                            include_price: bool = True,
                            return_rewards: bool = False,
                            return_state: bool = False,
                            cost_rate_overrides: dict[int, float] | None = None):
    """Drift-aware one-bar close-execution evaluation of causal masked weights."""
    from . import metrics as M

    # `end` is an exclusive decision-bar boundary. The last complete outcome
    # inside [start,end) belongs to decision bar end-2 and return bar end-1.
    end_i = min(end - 1, weights.shape[0] - 1, universe.n_bars - 1)
    start = max(0, start)
    if end_i <= start + 2:
        raise ValueError("evaluation window too short")
    n = universe.n_assets
    w_prev = np.zeros(n, dtype=np.float64)
    rets: list[float] = []
    turnovers: list[float] = []
    cost = fee_rate + slippage_rate
    rebalance_every = max(1, int(rebalance_every))
    for t in range(start, end_i):
        raw_w = weights[t]
        if not np.any(np.isfinite(raw_w)):
            # A fully missing row means no immutable instruction existed at this
            # bar, not an explicit liquidation to cash.
            w = w_prev.copy()
        else:
            w = np.nan_to_num(raw_w, nan=0.0, posinf=0.0, neginf=0.0).copy()
        if rebalance_every > 1 and (t - start) % rebalance_every != 0:
            w = w_prev.copy()
        if rebalance_band > 0.0:
            dev = np.abs(w - w_prev)
            skip = (dev <= rebalance_band) & (w != 0.0)
            w = np.where(skip, w_prev, w)
        to = float(np.abs(w - w_prev).sum())
        sr = np.expm1(universe.close_to_close_ret[t + 1])
        funding_cash = 0.0
        if funding_rates is not None:
            # Funding is charged on settlement-time notional, after the bar's
            # price move, and is a cash transfer rather than a return add-on.
            # Even when price PnL is excluded for attribution, the position path
            # still experiences real price drift and settlement notionals.
            end_notional = w * (1.0 + sr)
            funding_cash = -float(np.dot(end_notional, funding_rates[t + 1]))
        price_component = float(np.dot(w, sr)) if include_price else 0.0
        wealth = max(1.0 + price_component + funding_cash, 1e-8)
        state_wealth = max(1.0 + float(np.dot(w, sr)) + funding_cash, 1e-8)
        short_notional = float(np.maximum(0.0, -w).sum())
        borrow = (short_borrow_rate / bars_per_year) * short_notional
        rate = float(cost_rate_overrides.get(t, cost)) if cost_rate_overrides is not None else cost
        cost_amount = rate * to
        rets.append(float(np.log(wealth)) - cost_amount - borrow)
        turnovers.append(to)
        w_prev = (w * (1.0 + sr)) / state_wealth
    arr = np.asarray(rets, dtype=np.float64)
    stats = M.summary(arr, periods=bars_per_year)
    stats["mean_turnover"] = float(np.mean(turnovers))
    if return_rewards and return_state:
        return stats, arr, w_prev
    if return_rewards:
        return stats, arr
    if return_state:
        return stats, w_prev
    return stats
