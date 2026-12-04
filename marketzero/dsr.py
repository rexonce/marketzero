"""Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

The honest headline metric once multiple configurations have been tried:
even if every backtest was leak-free, the BEST of N trials has an inflated
Sharpe by pure selection. DSR asks: given the number of trials, the
non-normality of returns, and the sample length, is the observed Sharpe
significantly above zero AFTER accounting for selection bias?

We implement the standard form: the expected maximum Sharpe of N independent
trials of a true-null strategy sets the hurdle; the observed Sharpe must
exceed it in probability units.
"""
from __future__ import annotations

import numpy as np


def _norm_cdf(x: float) -> float:
    from math import erf
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse normal CDF (Acklam's approximation, |err| < 1.2e-9)."""
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def expected_max_sharpe(n_trials: int, sr_std: float = 1.0) -> float:
    """E[max of N independent null Sharpe estimates] ~ the selection hurdle.

    Uses the standard normal extreme-value approximation for the expectation
    of the maximum: E[max] ~ gamma_inverse correction of the (N)-quantile."""
    if n_trials <= 1:
        return 0.0
    euler_mascheroni = 0.5772156649
    z = _norm_ppf(1.0 - 1.0 / n_trials)
    z2 = _norm_ppf(1.0 - 1.0 / (n_trials * np.e))
    return float((1 - euler_mascheroni) * z + euler_mascheroni * z2) * sr_std


def deflated_sharpe(returns: np.ndarray, n_trials: int, periods: int = 365,
                    bench_sharpe: float = 0.0) -> dict:
    """DSR: probability that the true Sharpe exceeds the selection hurdle.

    returns: per-bar log returns of the strategy (out-of-sample only!)
    n_trials: number of configurations tried (from the experiment registry)
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20:
        return {"dsr": 0.0, "sharpe": 0.0, "hurdle": 0.0, "note": "too few bars"}
    mean, sd = r.mean(), r.std(ddof=1)
    if sd < 1e-12:
        return {"dsr": 0.0, "sharpe": 0.0, "hurdle": 0.0, "note": "zero variance"}
    sr = mean / sd                          # per-bar sharpe
    # skew/kurtosis of the per-bar returns drive the estimation error
    m3 = ((r - mean) ** 3).mean()
    m4 = ((r - mean) ** 4).mean()
    skew = m3 / (sd ** 3 + 1e-12)
    kurt = m4 / (sd ** 4 + 1e-12)           # non-excess kurtosis
    # variance of the Sharpe estimate itself (Lo 2002 / Mertens correction)
    var_sr = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr ** 2) / (n - 1.0)
    var_sr = max(var_sr, 1e-12)
    ann = np.sqrt(periods)
    sr_ann = sr * ann
    # the selection hurdle in annualized units
    hurdle = expected_max_sharpe(n_trials) * np.sqrt(var_sr) * ann
    z = (sr_ann - bench_sharpe - hurdle) / (np.sqrt(var_sr) * ann)
    return {
        "dsr": round(float(_norm_cdf(z)), 4),
        "sharpe_ann": round(float(sr_ann), 3),
        "hurdle_ann": round(float(hurdle), 3),
        "skew": round(float(skew), 3),
        "kurtosis": round(float(kurt), 3),
        "n_bars": n,
        "n_trials": n_trials,
    }
