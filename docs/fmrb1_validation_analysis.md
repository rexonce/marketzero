# FMRB-1 Official Validation Analysis

Date: 2026-12-21  
Protocol: `FMRB1-CAX-SCIENCE-v1.1`  
Implementation freeze commit: `7d4690382d2baafa2afbf11b48694c60cb22f6b9`  
Published root commitment: `770a2ca2c9a764ba1ecea45e7871916f2e07b0035830d9cc7e34cb255c98036a`

## Official decision

**INCONCLUSIVE.**

This is the exact frozen decision-rule outcome. It is neither PASS nor FAIL: no required practical-improvement contrast cleared the preregistered margin, but the fixed-control failure condition was also not met. There was no top-up run, no seed replacement, no margin/action-menu revision, and no post-hoc benchmark redesign.

## Provenance and replay evidence

- Official runtime: 26.85 seconds with 8 worker processes.
- Outcome rows: 12,132; policy rows: 8,400; scored validation episodes: 1,050.
- Validation root commitment in the output matches the published commitment exactly.
- `outcome_matrix.csv` SHA-256: `74452a5055eee9087a3b55631ff7527fa1fe756d5ae9bfdd8a959bb8a7f63cb0`
- `policy_rows.csv` SHA-256: `64afd4e2f93cc432f53e3c8cdfc96f21847cd5ce8cba821c004c097723b36210`
- `evaluation.json` SHA-256: `25a8dcd5643ce2ce089676b11ba623b54aaf7c725d12e71ce9a126c6449519d8`
- Re-running the frozen evaluation from the archived policy CSV reproduced every contrast, interval, and decision to within `4.8e-18` (floating-point CSV/accumulation roundoff only); the decision was unchanged.

## Frozen contrast results

Positive means transfer is better. Intervals below are conservative envelopes of the asset-cluster and 3-month-block bootstrap intervals.

| contrast | mean | conservative interval | interpretation |
|---|---:|---:|---|
| C1 transfer − fixed_rev18 | -0.001962 | [-0.006986, 0.003443] | not better; not statistically harmful enough for FAIL |
| C2 transfer − within_recent6 | 0.001764 | [-0.003754, 0.007780] | positive point estimate, far below practical certainty |
| C3 transfer − static_contextual | 0.001454 | [-0.004812, 0.008483] | no established continual-updating benefit |
| C4 transfer − placebo_context | -0.000421 | [-0.004313, 0.003346] | no established semantic-context benefit |

Required PASS conditions were lower bound above `0.005` for both C1 and C2 and above zero for C4. None of these lower bounds cleared its threshold. FAIL required the upper bound below zero for C1 or C2, which also did not occur.

## Absolute performance diagnostics

Mean episode rank IC by policy:

| policy | mean | median |
|---|---:|---:|
| fixed_rev18 / fixed_best_train | 0.059670 | 0.059954 |
| placebo_context | 0.058129 | 0.059726 |
| transfer_contextual | 0.057708 | 0.060043 |
| within_mean | 0.056636 | 0.058160 |
| static_contextual | 0.056254 | 0.057643 |
| within_recent6 | 0.055944 | 0.057384 |
| uniform | 0.037713 | 0.038632 |

`fixed_best_train` selected `simple_rev18`, so it is numerically identical to `fixed_rev18` rather than an independent control.

Oracle diagnostics are noncausal and were not used by any controller:

- episode oracle mean: 0.125831
- uniform expectation: 0.037880
- best fixed action: `simple_rev18`, mean 0.059670
- oracle action frequencies: `simple_rev18` 288, `simple_closepos` 227, `marketrel_ridge` 199, `meanrev_ridge` 142, `all_ridge` 106, `micro_ridge` 88 of 1,050 episodes.

Thus substantial noncausal action-selection headroom existed, but the causal transfer controller did not capture it beyond the strong fixed reversal baseline.

## Post-hoc descriptive mechanism audit

These observations are descriptive only and were not used to tune the benchmark:

1. `transfer_contextual` selected `simple_rev18` in 591/1,050 episodes. In those episodes its contrast with fixed is mechanically zero.
2. In the 459 episodes where it deviated from `simple_rev18`, its mean disadvantage relative to fixed was -0.004487 (median -0.002044). Deviations therefore hurt on average, but not enough for the frozen FAIL interval.
3. The largest negative mean monthly contrasts versus fixed were 2024-12 (-0.04739), 2025-02 (-0.04654), and 2024-05 (-0.03958); positive months included 2024-08 (0.04263), 2024-11 (0.02939), and 2026-01 (0.02408). The effect is regime/month dependent rather than stable.
4. Transfer sometimes selected better-than-unconditional instances of alternative actions (for example selected `marketrel_ridge` mean 0.06436 versus unconditional 0.03761), but placebo and within-program controls also showed positive selection gaps. C4 did not support a semantic-context mechanism.
5. Transfer deviations were weakly associated with higher return volatility and lower lag-1 autocorrelation contexts, but these associations are descriptive and did not produce reliable improvement.

## Scientific interpretation

FMRB-1 does **not** establish that causally accumulated cross-program financial experiment experience improves predictive model selection on unseen crypto assets. The point estimates are near zero, the strongest fixed control remains ahead of the transfer controller on average, and the placebo contrast is slightly negative. At the same time, the frozen intervals are too wide to prove the absence of a small effect.

The strongest scientific conclusion is narrower and more useful:

> A strong simple reversal pipeline is difficult to beat with this small linear action menu; the current contextual transfer mechanism did not convert substantial oracle headroom into dependable causal improvement.

This result does not falsify all forms of financial research intelligence. It falsifies neither richer context representations nor costly experiment allocation, neither of which FMRB-1 tested. It does show that merely adding causal feedback memory and ridge-context transfer to this action menu is insufficient evidence of level-3 research intelligence.

## Non-claims

- This is predictive rank-IC model selection only.
- It is not market alpha, not portfolio construction, not execution validation, and not paper-trading readiness.
- It does not authorize live trading, real-money execution, or order placement.
