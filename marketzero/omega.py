"""CPU discovery pilot: walk-forward probability forecasts, not an execution model."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import exchange_calendars
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .hierarchy import build_hierarchy, direction

MODELS = ('prior', 'base', 'hierarchy', 'interactions')


def _model(x, y):
    return LogisticRegression(C=0.02, max_iter=500, solver='lbfgs').fit(x, y)


def _products(x, pairs):
    return np.column_stack([x[:, i] * x[:, j] for i, j in pairs])


def _discover(x, names, residual, keep=6):
    """Rank cross-level products of standardized features on TRAIN only.

    Batch candidates so that memory need not scale with the full search space.
    """
    pairs = [(i, j) for i, j in combinations(range(len(names)), 2)
             if names[i].split('_', 1)[0] != names[j].split('_', 1)[0]]
    scores = []
    for offset in range(0, len(pairs), 32):
        block = _products(x, pairs[offset:offset + 32])
        z = StandardScaler().fit_transform(block)
        scores.extend(np.abs(z.T @ residual) / len(x))
    chosen = [pairs[i] for i in np.argsort(-np.asarray(scores), kind='stable')[:keep]]
    return chosen, len(pairs)


def _forecast(train, y, test, base):
    names = list(train.columns)
    scaler = StandardScaler().fit(train)
    x = scaler.transform(train).clip(-6, 6)
    v = scaler.transform(test).clip(-6, 6)
    mask = train.columns.str.startswith(base + '_')
    if not mask.any() or mask.all():
        raise ValueError('Need both base and higher timeframe features')
    full = _model(x, y)
    residual = y - full.predict_proba(x)[:, 1]
    chosen, tried = _discover(x, names, residual)
    extra = StandardScaler().fit(_products(x, chosen))
    xe = np.column_stack((x, extra.transform(_products(x, chosen))))
    ve = np.column_stack((v, extra.transform(_products(v, chosen))))
    probabilities = {
        'prior': np.full(len(v), y.mean()),
        'base': _model(x[:, mask], y).predict_proba(v[:, mask])[:, 1],
        'hierarchy': full.predict_proba(v)[:, 1],
        'interactions': _model(xe, y).predict_proba(ve)[:, 1],
    }
    return probabilities, {'candidates': tried, 'selected': [
        f'z({names[i]}) * z({names[j]})' for i, j in chosen]}


def _scores(predictions):
    y = predictions['up'].to_numpy()
    result = {}
    for key in MODELS:
        p = predictions[key].to_numpy()
        result[key] = {'brier': float(np.mean((p - y)**2)),
                       'accuracy': float(np.mean((p >= 0.5) == y))}
    return result


def walk_forward(features: pd.DataFrame, close: pd.Series, base: str,
                 horizon: int, folds: int = 4):
    """Expanding training; fixed grid boundaries determined before dropping invalid rows."""
    if folds < 1 or not features.index.equals(close.index):
        raise ValueError('Expected matching grids and at least one fold')
    if not features.index.is_monotonic_increasing or not features.index.is_unique:
        raise ValueError('The decision clock must be strictly increasing')
    labels = direction(close, horizon)
    eligible = np.isfinite(features.to_numpy()).all(axis=1) & labels.notna().to_numpy()
    n = len(close)
    cuts = np.linspace(n // 2, n, folds + 1, dtype=int)
    times = np.arange(n)
    predictions, audit = [], []
    for fold, (left, right) in enumerate(zip(cuts[:-1], cuts[1:]), 1):
        # Purge by actual grid positions: even the last train label is known
        # strictly before evaluation. Never borrow labels from the next fold.
        train = np.flatnonzero(eligible & (times + horizon < left))
        test = np.flatnonzero(eligible & (times >= left) & (times + horizon < right))
        if len(train) < 100 or len(test) < 20 or labels.iloc[train].nunique() < 2:
            raise ValueError(f'Fold {fold}: insufficient history after warmup, gaps or purge')
        with threadpool_limits(limits=1):
            prob, search = _forecast(features.iloc[train], labels.iloc[train].to_numpy(),
                                     features.iloc[test], base)
        part = pd.DataFrame(prob, index=features.index[test])
        part['up'] = labels.iloc[test]
        part['target_utc'] = close.index[test + horizon]
        part['fold'] = fold
        predictions.append(part)
        audit.append({'fold': fold, 'train_rows': len(train), 'test_rows': len(test),
                      'last_train_label': close.index[train[-1] + horizon].isoformat(),
                      'first_test_decision': part.index[0].isoformat(),
                      'last_test_label': part.target_utc.iloc[-1].isoformat(),
                      'scores': _scores(part), **search})
    out = pd.concat(predictions)
    return out, {'horizon_bars': horizon, 'oos_rows': len(out), 'scores': _scores(out),
                 'folds': audit}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--market', choices=['crypto', 'xnys'], required=True)
    p.add_argument('--base', required=True)
    p.add_argument('--as-of', required=True, help='Last timestamp allowed (UTC)')
    p.add_argument('--horizons', type=int, nargs='+', default=[1])
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    bars = pd.read_csv(args.csv, index_col='date', parse_dates=['date'])
    features, close = build_hierarchy(bars, args.market, args.base, args.as_of)
    report = {'input': args.csv.name, 'sha256': _hash(args.csv), 'market': args.market,
              'source_sha256': {name: _hash(Path(__file__).with_name(name))
                                for name in ('hierarchy.py', 'omega.py')},
              'versions': {m.__name__: m.__version__ for m in (np, pd, sklearn, exchange_calendars)},
              'as_of': args.as_of, 'base': args.base, 'features': list(features.columns),
              'first_close': close.index[0].isoformat(), 'last_close': close.index[-1].isoformat(),
              'grid_rows': len(close), 'missing_slots': int(close.isna().sum()), 'experiments': []}
    args.out.mkdir(parents=True, exist_ok=False)
    for h in args.horizons:
        pred, result = walk_forward(features, close, args.base, h)
        pred.to_csv(args.out / f'predictions_{h}.csv', index_label='decision_utc')
        report['experiments'].append(result)
        print(f'{args.market} {args.base} +{h} | Brier (lower is better):',
              {k: round(v['brier'], 6) for k, v in result['scores'].items()})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n',
                                           encoding='utf-8')


if __name__ == '__main__':
    main()
