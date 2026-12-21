# FMRB-2 Official Validation Analysis

Date: 2026-12-21  
Protocol: `FMRB2-CAX-POWER-v1.1`  
Implementation freeze commit: `35a25ab7d0f92bb9c4bd5905d8cad6cb3525498b`  
Published root commitment: `93259aca5b7c38a65289615a3cafd20deda313dc0c133caa450517017d99b557`

## Official decision

**INCONCLUSIVE.**

This is the exact frozen decision-rule outcome from exactly one official validation run. There was no top-up run, no seed replacement, no asset replacement, no margin/action-menu revision, and no post-hoc benchmark redesign.

## Provenance and replay evidence

- Official runtime: 92.43 seconds with 8 worker processes.
- Outcome rows: 23,172; policy rows: 22,400; scored validation episodes: 2,800.
- Validation root commitment in the output matches the published commitment exactly.
- `outcome_matrix.csv` SHA-256: `77dcee60f5167740ec27592fe3599a32d3e2b0bad620da6318b3fa4c4ff81fb9`
- `policy_rows.csv` SHA-256: `c8bdc9dc12c97f86ae51726ad5b8c761196310a0c641450f0ba011e9ab227055`
- `evaluation.json` SHA-256: `6d53f1635b491ce8e54937a887ac80d75be4127f54dbc3857882540462fe330c`
- Replaying the frozen policy simulation from the archived outcome matrix reproduced the archived policy rows exactly: zero action mismatches and maximum reward difference `0.0`.
- Re-running the frozen evaluation from the archived policy rows reproduced the decision and every contrast to within `4.34e-18` (floating-point/CSV roundoff only).

## Frozen contrast results

Positive means transfer is better. In this validation the joint asset-by-month-block interval was the widest component in every contrast, so the conservative interval equals the joint interval.

| contrast | mean | conservative interval | half-width |
|---|---:|---:|---:|
| C1 transfer − fixed_rev18 | 0.008378 | [0.001039, 0.016487] | 0.007724 |
| C2 transfer − within_recent6 | 0.002213 | [-0.002808, 0.007483] | 0.005146 |
| C3 transfer − static_contextual | 0.007060 | [-0.000546, 0.014676] | 0.007611 |
| C4 transfer − placebo_context | 0.002491 | [-0.001528, 0.006658] | 0.004093 |

Required PASS-TRANSFER conditions were lower bound above `0.005` for both C1 and C2 and above zero for C4. They were not met. FAIL-HARM required an upper bound below zero for C1 or C2, and FAIL-PRACTICAL required an upper bound below the margin for C1 or C2. Those conditions were also not met. Therefore the frozen result is neither success nor practical failure.

The C1 sensitivity envelope lies above zero, but this should not be overread as exact statistical significance: the preregistered resampler is a conservative dependence-sensitivity envelope, not exact finite-sample inference, and it does not re-simulate counterfactual adaptive-controller trajectories.

## Absolute performance diagnostics

Mean episode rank IC by policy:

| policy | mean | median |
|---|---:|---:|
| transfer_contextual | 0.070520 | 0.070066 |
| within_recent6 | 0.068307 | 0.067725 |
| placebo_context | 0.068029 | 0.067916 |
| within_mean | 0.067066 | 0.067677 |
| static_contextual | 0.063459 | 0.061057 |
| fixed_rev18 / fixed_best_train | 0.062142 | 0.062103 |
| uniform | 0.051960 | 0.052416 |

`fixed_best_train` again selected `simple_rev18`, so it is numerically identical to `fixed_rev18` rather than an independent control.

Oracle diagnostics are noncausal and were not used by any controller:

- episode oracle mean: 0.136192
- uniform expectation: 0.050191
- best fixed action: `simple_rev18`, mean 0.062142
- oracle action frequencies among 2,800 episodes: `simple_rev18` 630, `simple_closepos` 598, `marketrel_ridge` 581, `micro_ridge` 344, `meanrev_ridge` 332, `all_ridge` 315

## Post-hoc descriptive mechanism audit

These observations are descriptive only and were not used to tune FMRB-2.

### 1. The point estimate improved relative to FMRB-1, but the central question remains unresolved

Unlike FMRB-1, the transfer controller had positive mean contrasts over fixed reversal and static contextual memory. It also had the highest raw mean episode reward. However, the contrast against the strong within-asset recent control was only 0.002213, and the semantic-placebo contrast was only 0.002491 with an interval containing negative values.

Thus the outcome is consistent with a small adaptive benefit, but it does not establish that episode-specific semantic context is the causal source. Much of the apparent benefit may come from asset-local adaptation, recent reward feedback, or noise-selection mechanics shared with placebo/local controls.

### 2. The effect is regime-dependent, not stable continual improvement

Year-level mean contrasts were:

| year | C1 vs fixed | C2 vs within-recent | C3 vs static | C4 vs placebo | transfer deviation rate |
|---|---:|---:|---:|---:|---:|
| 2024 | 0.007327 | 0.003882 | 0.006629 | 0.004441 | 45.8% |
| 2025 | 0.003110 | 0.003684 | 0.007335 | 0.000369 | 59.1% |
| 2026 | 0.015270 | -0.001212 | 0.007231 | 0.002677 | 73.5% |

The controller deviated from `simple_rev18` more often over time. In 2026 the large C1 gain coincided with a negative C2 contrast; that means part of the apparent gain over fixed may reflect deterioration of fixed/local baselines in that regime rather than robust superiority of transfer.

### 3. Benefits are broad but concentrated in noisy/low-liquidity assets

The C1 asset-mean sign distribution was 46 positive, 33 negative, and 1 exactly zero. The effect was therefore not one asset alone. Nevertheless concentration was material:

- largest positive asset means: BNTUSDT 0.1149, AUDIOUSDT 0.0743, MBLUSDT 0.0724, AMPUSDT 0.0548, JSTUSDT 0.0511;
- most negative: ILVUSDT -0.0193, RAYUSDT -0.0175, CKBUSDT -0.0155;
- the five largest positive asset-mean contrasts sum to about 55% of the net all-asset C1 contrast sum;
- the correlation between asset mean C1 and asset mean absolute raw reward magnitude was 0.679;
- the correlation with initial log median dollar volume was -0.193.

This does not prove an artifact. It does show that equal-weighted raw rank-IC contrasts are influenced by asset scale/liquidity heterogeneity and that much of the effect is concentrated where predictive rewards are larger and noisier.

### 4. Semantic context remains weakly separated from placebo

Transfer and placebo chose the same action in 61.4% of episodes. Both showed positive selected-action gaps relative to unconditional action means, so selected-action gaps alone are not evidence of semantic context. For example, transfer selections of `marketrel_ridge` had mean 0.0849 versus unconditional 0.0572, but placebo selections of the same action also had mean 0.0791. The placebo comparison is the meaningful one, and C4 did not clear its evidential threshold.

### 5. Realized oracle headroom is still mostly winner's curse

The action that won episode \(m\) had mean same-episode reward 0.1361. In the next episode, that same action's mean fell to 0.0651, only 0.00267 above next-episode `simple_rev18` at 0.0624. The oracle winner repeated in 23.7% of adjacent episodes versus 16.7% under uniform chance. Within-asset action reward lag-1 correlations averaged only 0.106.

Therefore the large episode-oracle mean of 0.1362 must not be interpreted as attainable causal headroom. Most realized episode-winning performance is noise selection and/or fast instability rather than durable structure that a causal researcher could learn.

### 6. Sub-month measurement reliability remains extremely low

Interleaved odd/even split-half diagnostics confirm the central measurement problem:

- pooled action reward split-half correlation: 0.0734; Spearman-Brown reliability: 0.1368;
- `simple_rev18` split-half correlation: -0.1465;
- other action split-half correlations ranged only from 0.0809 to 0.1204;
- mean action-contrast split-half correlation across action pairs: 0.0465; median: 0.0342;
- mean absolute odd/even split difference for action contrasts: 0.1462, dwarfing the 0.005 practical margin.

This does not prove that all variation is measurement noise: predictive structure may genuinely invert at sub-month frequency, and interleaving autocorrelated time-series observations is not a perfect reliability experiment. Either way, monthly episode outcomes are dominated by measurement noise and/or fast instability. Individual episode winners are weak evidence about latent action quality.

## Scientific interpretation

FMRB-2 is more informative than a plain negative result:

> In a larger fresh validation cohort, the adaptive transfer controller showed positive point evidence over fixed reversal, and the dependence-sensitivity envelope for that contrast lay above zero. But the improvement was not large enough to establish the frozen practical margin, was not robustly separated from within-asset recent adaptation or placebo context, and occurred in a measurement regime where episode-level feedback is extremely noisy or unstable.

The most defensible interpretation is therefore not “transfer works” and not “transfer is useless.” It is:

> A small positive adaptive effect may exist, but the current hard winner-take-all contextual controller does not convincingly convert episode-specific semantic evidence into practically meaningful causal improvement. The main bottleneck is now measurement reliability/noise selection, not merely cohort size.

## Consequences for the next benchmark

FMRB-2 validation assets are now burned for future unseen-validation claims. They may later become development/memory assets only. The next benchmark must not simply repeat the same design with more assets. It should be preregistered around the measurement and estimation bottleneck:

1. model latent action performance rather than treating each noisy monthly rank IC as exact feedback;
2. compare hard winner-take-all selection against hierarchical Bayesian partial pooling, dynamic discounting, and/or forecast-combination/stacking controllers;
3. include simple equal-weight or fixed-combination controls because the forecast-combination literature shows simple combinations are often strong;
4. preserve strong fixed, within-asset, static-context, placebo, and no-transfer controls;
5. use noise-aware or persistence-aware oracle diagnostics rather than realized episode winners;
6. address asset scale/liquidity heterogeneity explicitly before validation rather than letting high-noise assets dominate by accident;
7. improve reward reliability through repeated/batched experiment measurements or a preregistered reliability-aware estimand, while recognizing that longer aggregation may destroy genuinely fast structure;
8. use a fresh blind validation cohort and the same root-commitment/one-run discipline.

The literature motivation is direct: winner's-curse results warn against selecting a single best model from noisy estimated performance; forecast-combination and hierarchical-stacking literature shows that partial pooling and combination can be more robust than hard selection. This is a mechanism hypothesis to be falsified, not a promise of improvement.

## Non-claims

- This is predictive rank-IC model selection only.
- It is not market alpha, not portfolio construction, not execution validation, and not paper-trading readiness.
- It does not authorize live trading, real-money execution, or order placement.
- The validation cohort is survivor-conditioned and liquidity/volatility filtered; it is not an unbiased investable-crypto universe.
