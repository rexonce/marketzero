import numpy as np

from marketzero.alpha_search import AlphaPool
from marketzero.equities import synthetic_equity_universe
from marketzero.meta_portfolio import build_action_book, compute_meta_features
from marketzero.meta_policy import (
    collect_behavior_rows,
    context_vector,
    evaluate_contextual_policy,
    fit_contextual_histgb,
    fit_contextual_ridge,
)


def test_contextual_ridge_learns_simple_action_values():
    rng = np.random.default_rng(3)
    n_rows, n_meta, n_actions, n_assets = 200, 3, 2, 2
    rows = []
    cf = np.zeros((n_rows, n_actions), dtype=np.float64)
    for i in range(n_rows):
        meta = rng.normal(size=n_meta)
        last = int(rng.integers(0, n_actions))
        w = rng.normal(scale=0.1, size=n_assets)
        x = context_vector(meta, last, w, n_actions)
        rows.append(x)
        cf[i, 0] = 0.01 * meta[0]
        cf[i, 1] = -0.01 * meta[0]
    pol = fit_contextual_ridge(
        np.asarray(rows), cf,
        n_bar_features=n_meta,
        n_actions=n_actions,
        ridge_alpha=1e-6,
    )
    pos = context_vector(np.array([1.0, 0.0, 0.0]), 0, np.zeros(n_assets), n_actions)
    neg = context_vector(np.array([-1.0, 0.0, 0.0]), 0, np.zeros(n_assets), n_actions)
    assert pol.predict(pos)[0] > pol.predict(pos)[1]
    assert pol.predict(neg)[1] > pol.predict(neg)[0]


def test_behavior_collection_and_greedy_evaluation_are_causal_interfaces():
    u = synthetic_equity_universe(["A", "B", "C", "D"], n_days=140, seed=11)
    book = build_action_book(u, AlphaPool(), long_only=False, max_weight=0.3)
    meta, _ = compute_meta_features(u, book, execution="next_open")
    kwargs = dict(
        execution="next_open",
        fee_rate=0.0002,
        slippage_rate=0.0002,
        short_borrow_rate=0.01,
        bars_per_year=252,
        obs_window=8,
        rebalance_band=0.0,
    )
    rows, cf = collect_behavior_rows(meta, u, book, start=30, end=100, seed=5, value_horizon=3, **kwargs)
    assert rows.shape[0] == cf.shape[0]
    assert len(rows) < 70
    assert cf.shape[1] == book.n_actions
    assert rows.shape[1] == meta.shape[1] + book.n_actions + u.n_assets + 3
    pol = fit_contextual_ridge(
        rows, cf,
        n_bar_features=meta.shape[1],
        n_actions=book.n_actions,
    )
    out = evaluate_contextual_policy(pol, meta, u, book, start=100, end=135, **kwargs)
    assert len(out["rewards"]) == len(out["actions"]) == len(out["turnovers"])
    assert np.all(np.isfinite(out["rewards"]))


def test_contextual_histgb_learns_nonlinear_sign_interaction():
    rng = np.random.default_rng(7)
    n_rows, n_meta, n_actions, n_assets = 180, 2, 2, 2
    rows = []
    cf = np.zeros((n_rows, n_actions), dtype=np.float64)
    for _ in range(n_rows):
        meta = rng.normal(size=n_meta)
        x = context_vector(meta, 0, rng.normal(scale=0.1, size=n_assets), n_actions)
        rows.append(x)
        regime = float(meta[0] * meta[1] > 0.0)
        cf[len(rows) - 1] = [0.01 * regime, 0.01 * (1.0 - regime)]
    pol = fit_contextual_histgb(
        np.asarray(rows), cf,
        n_bar_features=n_meta,
        n_actions=n_actions,
        max_iter=40,
        seed=3,
    )
    same = context_vector(np.array([1.0, 1.0]), 0, np.zeros(n_assets), n_actions)
    opposite = context_vector(np.array([1.0, -1.0]), 0, np.zeros(n_assets), n_actions)
    assert pol.predict(same)[0] > pol.predict(same)[1]
    assert pol.predict(opposite)[1] > pol.predict(opposite)[0]
