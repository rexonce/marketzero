# FMRB-3 Official Validation Analysis

Date: 2026-12-21  
Protocol: `FMRB3-COMBO-EB-v1.0`  
Implementation freeze commit: `1bed1e6ce617bbaa521d8f339925c2594ba27b3d`  
Published root commitment: `1129f2643b6d8c53936fce248a3914952cfb2fd494b3f2ff7bd9851c50635ea8`

## Official decision

**FAIL-PRACTICAL.**

This is the exact frozen decision-rule outcome from exactly one official validation run. There was no top-up run, no seed replacement, no asset replacement, no margin/action-menu revision, and no post-hoc benchmark redesign.

The meaning is precise and narrow: the conservative upper endpoint for `C7 = transfer_eb - fixed_combo3` was below the pre-registered practical margin of `0.005`. The run therefore falsifies practical incremental value of the frozen noise-aware adaptive architecture beyond the fixed causal combination control in this benchmark. It does **not** prove that every possible adaptive mechanism is useless, and it does not establish economic trading failure or success.

## Provenance and replay evidence

- Official runtime: 401.68 seconds with 8 worker processes.
- Validation episodes: 2,248 across 98 staggered-entry validation assets.
- Outcome rows: 36,410; policy rows: 33,720.
- Validation root commitment in the output matches the published commitment exactly.
- `outcome_matrix.csv` SHA-256: `2cd64e4c3c7f9af190f006b944fb0f55396cbef01d859a3f40be3ece2524d100`
- `policy_rows.csv` SHA-256: `aaa5086768547c084293108c571afba78f891d5479e1afb7f782458162176895`
- `evaluation.json` SHA-256: `cc0f50ea4dea9117278f831fe5f44b82029fc4ee1d94885e6ccac26e80923562`
- Replaying the frozen policy simulation from the archived outcome matrix reproduced the archived policy rows exactly: zero action mismatches and maximum reward difference `0.0`.
- Re-running the frozen evaluation from the replayed policy rows reproduced the decision and every contrast to within `4.77e-18` (floating-point/CSV roundoff only).

The private validation root remains outside the repository, owner-only, unpublished, and uncommitted.

## Frozen contrast results

Positive means the first policy is better. The conservative interval is the outer envelope of asset-cluster, contiguous-month-block, and joint asset-by-month-block bootstrap intervals.

| contrast | mean | conservative interval | n |
|---|---:|---:|---:|
| C1 combo3 − fixed_rev18 | 0.011334 | [0.002731, 0.019614] | 2,248 |
| C2 hard_atomic − fixed_rev18 | 0.000820 | [-0.007190, 0.008535] | 2,248 |
| C3 EB − hard full-menu | -0.000327 | [-0.002435, 0.001562] | 2,248 |
| C4 EB − within_recent6 | 0.006350 | [0.002347, 0.010566] | 2,248 |
| C5 EB − static_contextual | 0.004237 | [-0.000461, 0.008539] | 2,248 |
| C6 EB − placebo_EB | 0.002014 | [-0.001415, 0.005302] | 2,248 |
| C7 EB − fixed_combo3 | 0.000249 | [-0.003475, 0.004147] | 2,248 |
| C8 hard full-menu − fixed_combo3 | 0.000577 | [-0.003486, 0.004791] | 2,248 |

Frozen decision axes:

| axis | result |
|---|---|
| combination replication | INCONCLUSIVE |
| empirical-Bayes increment | INCONCLUSIVE |
| semantic evidence | INCONCLUSIVE |
| continual-memory evidence | PASS |

The primary architecture decision is nevertheless **FAIL-PRACTICAL** because the frozen rule order first tests harm/practical futility of adaptive benefit beyond combination: `hi(C7) = 0.004147 < 0.005`. `PASS-COMBINATION-BASELINE` was not reached because FAIL-PRACTICAL already triggered; separately, combination replication itself was only INCONCLUSIVE because `lo(C1) = 0.002731 < 0.005`.

The bootstrap remains a conservative dependence-sensitivity envelope, not exact finite-sample inference. It does not re-simulate counterfactual adaptive trajectories and cannot fully handle arbitrary persistent common shocks.

## Absolute performance diagnostics

Mean episode rank IC by policy:

| policy | mean | median |
|---|---:|---:|
| transfer_hard | 0.076895 | 0.077723 |
| transfer_eb | 0.076568 | 0.077145 |
| fixed_best_train / fixed_combo3 | 0.076318 | 0.079037 |
| placebo_eb | 0.074554 | 0.073790 |
| placebo_hard | 0.074488 | 0.073974 |
| static_contextual | 0.072331 | 0.073279 |
| within_mean | 0.072209 | 0.070823 |
| within_recent6 | 0.070218 | 0.069433 |
| transfer_hard_atomic | 0.065804 | 0.066812 |
| transfer_eb_atomic | 0.065240 | 0.066660 |
| fixed_rev18 | 0.064984 | 0.067518 |
| fixed_combo_all | 0.064284 | 0.064041 |
| within_recent6_atomic | 0.061799 | 0.060237 |
| uniform | 0.053609 | 0.053347 |

`fixed_best_train` selected `zmean_rev_closepos_marketrel` from pre-2024 development outcomes, so it was numerically identical to `fixed_combo3` rather than an independent control.

The ex-post best fixed action was also `zmean_rev_closepos_marketrel`, mean `0.076318`. That oracle diagnostic is noncausal, but here it agrees with the causally selected development-training fixed action. Episode oracle mean was `0.137725` versus uniform expectation `0.052491`; as in prior FMRB experiments, this realized oracle headroom must not be interpreted as attainable causal headroom.

## Post-hoc descriptive mechanism audit

These observations are descriptive only and were not used to tune FMRB-3.

### 1. The main adaptive result is near-exact cancellation around the fixed combination

`transfer_eb` deviated from `fixed_combo3` in 61.25% of episodes, yet the mean incremental reward was only `0.000249`. The year-level means were approximately `0.000490` in 2024, `0.000476` in 2025, and `-0.000002` in 2026. Only 30.0% of paired episodes were positive, and asset mean signs were 38 positive versus 58 negative.

Conditional on deviating from the fixed combination, `transfer_eb` had mean difference `+0.000407` but median `-0.001992`, with only 49.0% positive episodes. Thus the small positive mean came from a minority of larger positive deviations, not a consistent improvement. `transfer_hard` deviations had mean `+0.000859`, median `-0.003238`, and 47.9% positive. Placebo deviations were worse (`mean -0.002462`), so semantic/contextual adaptation may have reduced some damage, but not enough to create practical value.

### 2. The controller learned combination-heavy behavior, but selection added little beyond simply holding the combination

The most common `transfer_eb` choices were:

- `zmean_rev_closepos_marketrel`: 871 episodes (38.7%);
- `zmean_simple`: 592 (26.3%);
- `simple_rev18`: 362 (16.1%);
- `zmean_all`: 205 (9.1%);
- `zmean_rev_marketrel`: 123 (5.5%).

Thus the adaptive controller did discover that combination actions were attractive. However, because the fixed combination was already available as a control, this is not evidence of incremental scientific intelligence. The important question was whether it could know **when to deviate**. Under the frozen practical margin, it could not.

### 3. Empirical-Bayes shrinkage did not improve the hard controller

The EB controller agreed with hard transfer in 77.9% of episodes. `C3` was slightly negative (`mean -0.000327`) and inconclusive. This does not prove EB shrinkage is harmful or useless in general. It does falsify the stronger expectation that this particular frozen empirical-Bayes residual adjustment would visibly improve full-menu selection here.

The small effect is plausible given the disclosed approximation: residuals are in-sample ridge residuals and may understate noise, so the controller can under-shrink. But that is a mechanism diagnosis, not a post-hoc excuse or a license to retune the completed benchmark.

### 4. Continual memory beat within-asset recency, but this is not semantic intelligence by itself

`C4` passed positively: `transfer_eb` exceeded `within_recent6` by mean `0.006350`, with conservative interval `[0.002347, 0.010566]`. However, `C6` versus placebo was inconclusive and `C5` versus static contextual memory was also inconclusive. Therefore the defensible interpretation is narrow: full-menu cross-asset continual memory outperformed a weak within-asset recent control in this cohort, but the causal source is not shown to be episode-specific semantic context or continual updating sophistication.

This distinction matters. Beating `within_recent6` is not the central mission. The central mission is evidence that the system becomes a better financial scientist from episode-specific evidence.

### 5. Atomic hard-selection replication disappeared in the fresh cohort

`C2 = transfer_hard_atomic - fixed_rev18` had mean only `0.000820`, with conservative interval `[-0.007190, 0.008535]`. Atomic transfer means were `0.065804` hard and `0.065240` EB versus `0.064984` fixed reversal. The small positive FMRB-2 transfer signal therefore did not robustly replicate in the fresh atomic-only diagnostic. This strengthens the interpretation that the earlier hard-selection benefit was fragile and/or regime-dependent.

### 6. Combination evidence is promising but regime-dependent and not yet a PASS

`C1` mean was `0.011334`, large relative to the margin, but the conservative lower endpoint was only `0.002731`. Year-level means were:

| year | episodes | mean C1 | positive fraction |
|---|---:|---:|---:|
| 2024 | 330 | 0.013811 | 60.6% |
| 2025 | 840 | 0.003383 | 51.9% |
| 2026 | 1,078 | 0.016772 | 60.0% |

Asset means were positive for 69 assets and negative for 29. The effect was broad but heterogeneous. `IQUSDT` alone contributed a large positive sum; the five largest positive asset sums represented about 34% of net positive C1 sum. This is not proof of an artifact, but it warns against treating the point estimate as uniform structure.

The unbalanced panel also means year comparisons are not compositionally identical: only 14 assets entered in 2024-01, while all 98 were active by 2026-07. The paired-contrast estimand remains exact for the frozen eligible episode set, but calendar-time interpretation must account for cohort composition.

### 7. Winner's curse remains dominant

The action that won an episode had mean same-episode reward `0.137259`. In the next episode, that same action's mean fell to `0.063769`, slightly **below** next-episode fixed reversal at `0.065711` (difference `-0.001942`). Oracle winner repeat was 13.6% versus 9.1% under full-menu uniform chance.

This is a decisive measurement warning. Most realized episode-winning performance remains noise selection and/or fast instability. The existence of a large ex-post oracle mean does not imply attainable causal adaptive headroom.

### 8. Broader diversification was not automatically better

Mean rewards were `0.076318` for `zmean_rev_closepos_marketrel`, `0.073353` for `zmean_simple`, but only `0.064284` for `zmean_all` and `0.044088` for `zmean_ridges`. Equal-weight combination helped when the components were complementary simple/reversal/market-relative pipelines; adding weaker or redundant ridge components diluted it. This is consistent with forecast-combination theory only in a qualified sense: combination is robust when component selection is already sensible, not as a universal claim that more averaging is always better.

## Scientific interpretation

FMRB-3 is the cleanest negative architectural result so far:

1. A fixed causal combination was a strong enough baseline to erase the apparent benefit of episode-specific hard/noise-aware selection.
2. The adaptive controller successfully gravitated toward combinations, but that is not incremental intelligence because the fixed combination control already encoded that knowledge.
3. Neither empirical-Bayes shrinkage nor semantic context produced the required practical separation.
4. The prior small atomic-transfer effect did not replicate strongly in the fresh cohort.
5. Winner's-curse diagnostics again show that episode winners are weak evidence about future action quality.

The result does **not** say markets are efficient, prediction is impossible, combinations are profitable, or adaptive intelligence is impossible. The reward is monthly rank IC in a survivor-conditioned crypto research benchmark, not economic return. The cohort is unbalanced and the inference envelope is conservative. Most importantly, the test applies to the frozen controller family; it does not rule out selective adaptation, uncertainty-aware abstention, causal combination-weight estimation, richer research actions, or better measurement designs.

## Consequence for the next iteration

The next scientific question should not be “can the same selector win with more assets?” FMRB-3 has already made that framing less credible. The more precise hypothesis is:

> A better financial scientist may be valuable not because it always adapts, but because it knows when evidence is too noisy to justify deviation from a robust combined baseline.

A future benchmark should therefore test **selective adaptation / abstention / fallback** or **noise-aware combination-weight estimation**, not merely harder winner-take-all selection. Any such benchmark must use a new preregistration, a fresh or otherwise valid validation design, strong fixed-combination controls, and explicit winner's-curse diagnostics. FMRB-3 validation assets are burned for unseen-validation claims.

No trading, paper-trading readiness, or economic alpha is implied by this result.
