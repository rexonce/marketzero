# FMRB-4 Official Validation Analysis

Date: 2026-12-21  
Protocol: `FMRB4-CONTRAST-SEL-v1.0`  
Implementation freeze commit: `63365e6bb7d892af56574a055340f69f4b4c8f14`  
Execution commit: `dbc9f5003fcae85e0d8ebbb3ed7938a383d0504a`  
Published root commitment: `8e0041a4f5364550fba0ac6c782e46cfd8095dbe6ee426c9878563df17320516`

## Official decision

**INCONCLUSIVE.**

This is the exact frozen decision-rule outcome from exactly one completed official validation run. There was no top-up run, no seed replacement, no asset replacement, no margin/action-menu revision, and no post-hoc benchmark redesign.

The meaning is precise:

- `C7 = contrast_selective_eb - fixed_lam1` had mean `+0.003625` and conservative interval `[+0.000115, +0.006900]`.
- The point estimate and lower endpoint were positive, but the lower endpoint did not exceed the practical margin `0.005`.
- The upper endpoint was not below `0.005`, so the frozen **FAIL-PRACTICAL** rule did not trigger.
- `C5`, `C6`, and `C8` all had intervals crossing zero, so the full PASS rule did not trigger.

This is neither evidence of practical adaptive value nor evidence of practical futility. It is a narrow non-decision under the frozen rules.

## Commitment and execution timing

- Public root-commitment PR [#86](https://github.com/rexonce/marketzero/pull/86) was merged at `2026-12-21T09:51:44Z`.
- The validation branch was created at approximately `2026-12-21T09:54:51Z`; the runner stderr file was created at approximately `2026-12-21T09:54:56Z`, which is the best available start-time evidence.
- The official output finished at approximately `2026-12-21T09:58:45Z`.
- Official runtime recorded by the runner: `229.375` seconds with 4 worker processes.
- Code hash executed for `marketzero/fmrb4.py`: `566d1eecaee40ac73aed105d610a45b3257577faacbdb405348c277e284888f4`.
- Code hash executed for `scripts/run_fmrb4_validation.py`: `1fe0adbf9144574ab00e0b203e48e047c71586c2ce401097927523f554ee75aa`.
- Implementation-freeze document hash: `64a685fb8ef08571d317659f2ac420b295e457b699ceaf3417a51a1ab3c17a53`.
- Preregistration hash: `b81f2817c42ac2953f8382db741b186ffb39e841a3794020c3a07bb4d4f675fb`.
- Contamination-amendment hash: `bc9bc240cf3dabbc6088fd802ef5fd514df628c5057010159b13550b6574ae7b`.

The private validation root remains outside the repository, owner-only, unpublished, and uncommitted.

## Evidence hashes and replay verification

Raw immutable evidence was first published in [PR #87](https://github.com/rexonce/marketzero/pull/87). These raw files were not modified during analysis:

- `outcome_matrix.csv` SHA-256: `3b2bd1b760526ea7e468ba2d247779be43f93030a0720c2b574f76d17f1617ce`
- `policy_rows.csv` SHA-256: `dfde350a250c35583820380cd1bb99577058d3ba85c40a3508b16b926e265120`
- `evaluation.json` SHA-256: `62932cd31ef4e222a73328515a2fb97efaafeb3940db592f5edcc5d41065a268`

Validation scale:

- validation assets: 421
- validation months: 35 (`2024-01` through `2026-11`)
- evaluated episodes after the pre-committed eight-episode quarantine: 14,727
- policies: 10
- policy rows: 147,270
- outcome rows including development/reference assets: 44,745

Replay verification:

- policy replay row count matched exactly: 147,270 versus 147,270
- action mismatches: 0
- maximum reward difference: `0.0`
- replayed decision: `INCONCLUSIVE`, identical to archived decision
- maximum evaluation difference: `1.3878e-17`, floating-point/CSV roundoff only

The replay is provenance verification, not a second validation or top-up.

## Independent key-support audit requested before analysis

The user-supplied independent review `MarketZero_Devin_Review_FA_dbc9f50.md` correctly identified a potential compliance risk: pairwise deletion could in principle give different `(asset, month)` support to different frozen contrasts, contrary to the natural reading of “exactly the same eligible validation asset/month episodes.”

The requested audit was executed without changing the frozen runner or raw evidence:

- synthetic independent review script: exit code 0
- support-audit self-test: passed
- read-only support audit on the already published `policy_rows.csv`: exit code 0

Result for the official evidence:

- unique `(asset, month, policy)` triples: 147,270 out of 147,270 rows
- duplicate triples: 0
- quarantined rows present: 0
- non-null reward rows: 147,270
- missing reward rows: 0
- policy-table episode keys: 14,727
- union of contrast supports: 14,727
- intersection of contrast supports: 14,727
- `identical_support`: **true**
- all eight contrast key-set SHA-256 hashes: `506cf3438e97b22138dd2a26ea5c5a1384e7574036934cbc189f25203430d08c`
- symmetric difference versus C7: 0 for every contrast
- completely missing validation months: none

Therefore the independent concern is resolved **for this official run**: all C1-C8 contrasts use exactly the same 14,727 asset/month keys. This does not prove that the implementation would guarantee that property under missing data in other datasets; it is a property verified in the archived official evidence. The audit output is preserved in `artifacts/fmrb4_validation/support_audit.json`.

## Frozen contrast results

Positive means the first policy is better. The conservative interval is the outer envelope of asset-cluster, contiguous-month-block, and joint asset-by-month-block bootstrap intervals.

| contrast | mean | conservative interval | n |
|---|---:|---:|---:|
| C1 fixed − uniform | +0.059856 | [+0.051096, +0.069182] | 14,727 |
| C2 contrast mean − fixed | +0.004307 | [+0.000205, +0.008204] | 14,727 |
| C3 selective − contrast mean | -0.000683 | [-0.001782, +0.000381] | 14,727 |
| C4 selective − within | +0.001167 | [-0.001412, +0.003251] | 14,727 |
| C5 selective − absolute selective | +0.001357 | [-0.000023, +0.002793] | 14,727 |
| C6 selective − placebo | +0.001924 | [-0.000744, +0.004302] | 14,727 |
| C7 selective − fixed | +0.003625 | [+0.000115, +0.006900] | 14,727 |
| C8 selective − absolute mean | -0.000615 | [-0.001713, +0.000481] | 14,727 |

Frozen decision axes:

| axis | result |
|---|---|
| practical adaptation | INCONCLUSIVE |
| semantic context | INCONCLUSIVE |
| paired contrast increment | INCONCLUSIVE |
| selective superiority | INCONCLUSIVE |
| uncertainty-selective increment | INCONCLUSIVE |

The bootstrap remains a conservative dependence-sensitivity envelope, not exact finite-sample inference. It does not re-simulate counterfactual adaptive trajectories and cannot fully handle arbitrary persistent common shocks.

## Absolute performance diagnostics

Mean episode rank IC by policy:

| policy | mean | median |
|---|---:|---:|
| contrast_mean_eb | 0.226425 | 0.233333 |
| absolute_mean_eb | 0.226357 | 0.232468 |
| contrast_selective_eb | 0.225742 | 0.232468 |
| contrast_mean_hard | 0.224992 | 0.233083 |
| contrast_within_shrunk | 0.224576 | 0.232198 |
| absolute_selective_eb | 0.224385 | 0.232198 |
| contrast_placebo_selective_eb | 0.223818 | 0.231579 |
| fixed_best_pre2024 / fixed_lam1 | 0.222117 | 0.230134 |
| uniform | 0.162261 | 0.174026 |

`fixed_best_pre2024` selected `lam1p0` from pre-2024 development outcomes, so it was numerically identical to `fixed_lam1`, not an independent control. This duplication is explicit rather than hidden.

Episode oracle mean was `0.366812` versus fixed baseline mean `0.222117`, a realized oracle gap of `0.144695`. As in prior FMRB experiments, this ex-post gap is not attainable causal headroom.

## Post-hoc descriptive mechanism audit

These observations are descriptive only and were not used to tune FMRB-4 or alter its decision.

### 1. The adaptive signal is real enough to notice, but too small and fragile for the frozen practical claim

The primary selective controller beat fixed `lam1p0` by `+0.003625` on average. The lower conservative endpoint was barely positive (`+0.000115`), while the upper endpoint (`+0.006900`) was above the practical margin. This places the result exactly in the inferential middle: positive point evidence exists, but practical value is unresolved.

The effect was not uniform across time. Mean C7 by calendar year was approximately:

| year | episodes | mean C7 |
|---|---:|---:|
| 2024 | 5,044 | +0.004103 |
| 2025 | 5,052 | +0.004254 |
| 2026 | 4,631 | +0.002418 |

The weakest month was `2026-05` at `-0.021532`; the strongest was `2025-04` at `+0.036040`. Thus the average hides substantial month-level regime variation.

Asset-level C7 means were positive for 248 assets and negative for 173. The five largest positive asset contributions summed to `11.872` against a net C7 sum of `53.383`, so the effect was not concentrated in only a handful of assets, although it remained heterogeneous.

### 2. Adaptation occurs almost entirely inside the lambda family

The primary controller never chose `rev5`, `closepos_rev`, or `overnight_rev` in validation. Its action distribution was:

| action | episodes | fraction |
|---|---:|---:|
| `lam1p0` baseline fallback | 6,280 | 42.64% |
| `lam1p25` | 3,362 | 22.83% |
| `lam0p5` | 2,028 | 13.77% |
| `lam0p75` | 1,909 | 12.96% |
| `lam0p25` | 957 | 6.50% |
| `lam0p0` | 191 | 1.30% |

Therefore the scientific content of the benchmark is narrower than the full action menu might suggest: the controller learned meaningful cross-asset market-relative lambda calibration, but did not discover value in the other simple research actions. This is not evidence of general financial hypothesis discovery.

### 3. Selective abstention had some ranking signal, but the frozen `z >= 1` rule still cost performance

The uncertainty-selective controller is a strict coverage-restricted version of `contrast_mean_eb`: whenever they disagreed, the selective controller fell back to `lam1p0` rather than choosing a different active action.

Among the 11,912 episodes where the unselective mean controller chose a non-baseline action:

- 8,447 episodes (70.91%) were accepted by the selective controller;
- 3,465 episodes (29.09%) were rejected.

Descriptive active-action gain over fixed baseline:

| subset | n | mean gain | median gain | positive fraction | q10 | q90 | minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| accepted by selective rule | 8,447 | +0.006320 | +0.001299 | 50.24% | -0.076623 | +0.095408 | -1.036090 |
| rejected by selective rule | 3,465 | +0.002901 | 0.000000 | 49.44% | -0.061039 | +0.067186 | -0.437594 |

This is nuanced. The uncertainty score did rank opportunities in the right direction descriptively: accepted deviations had a larger mean gain than rejected deviations. But the rejected deviations were still positive on average, so abstaining from them cost performance; that is why C3 was negative (`-0.000683`). Moreover, accepted episodes had worse left tails, not better ones. The current uncertainty rule therefore cannot yet be interpreted as a safety mechanism or a validated risk-coverage improvement.

### 4. Conditional action performance is promising but not proof of causal context use

When the primary controller chose an active non-baseline action, the realized reward of that action was often above its unconditional validation mean. For example:

| selected action | n | selected reward mean | unconditional action mean | uplift versus unconditional | gain versus baseline |
|---|---:|---:|---:|---:|---:|
| `lam0p25` | 957 | 0.216066 | 0.206047 | +0.010019 | +0.010309 |
| `lam0p5` | 2,028 | 0.241119 | 0.215575 | +0.025544 | +0.009343 |
| `lam0p75` | 1,909 | 0.224904 | 0.222064 | +0.002840 | +0.005319 |
| `lam1p25` | 3,362 | 0.217406 | 0.215813 | +0.001593 | +0.004787 |

These are post-hoc conditional associations. They may reflect genuine causal context use, baseline regime effects, selection noise, or persistence in asset/month conditions. They are not independent validation of semantic context. The frozen test of that question is C6, which remained inconclusive.

### 5. Semantic/contextual adaptation has a positive point estimate but remains unproven

C6 (`selective - placebo`) mean was `+0.001924`, but the conservative interval was `[-0.000744, +0.004302]`. The selective and placebo controllers agreed in only 45.93% of episodes, so the placebo is behaviorally distinct; yet that distinction did not produce statistically decisive benefit.

Context-quartile diagnostics for C7 were descriptively regime-dependent:

- benefit was strongest in the highest beta quartile (`+0.010160`) and near zero/negative around middle beta values;
- benefit rose across market-correlation quartiles, reaching `+0.007838` in the highest quartile;
- benefit declined across lag-one autocorrelation quartiles, from `+0.006064` in the lowest to `+0.002666` in the highest;
- benefit was positive in intermediate market-volatility quartiles but negative in the highest market-volatility quartile (`-0.003190`).

This pattern is consistent with meaningful regime dependence, but also with multiple correlated contextual artifacts. It must not be elevated into a validated mechanism without a new preregistered test.

### 6. Winner's curse remains severe

The action that won an episode had mean same-episode reward `0.366812`. In the next monthly episode, that same action's mean fell to `0.150566`, while next-episode fixed `lam1p0` mean was `0.220984`. The next-month winner-minus-baseline mean was therefore `-0.070418` over 14,306 available transitions.

This is a decisive measurement warning. Realized episode winners are overwhelmingly noise selection and/or fast instability. Even if the adaptive controller has a small positive point estimate, it is not capturing most of the ex-post oracle gap in any causally meaningful sense.

### 7. Contrast and absolute mean controllers are nearly equivalent here

`contrast_mean_eb` and `absolute_mean_eb` had nearly identical mean rewards (`0.226425` versus `0.226357`). This is consistent with the linear-ridge equivalence noted in the independent review: for complete paired data and identical designs, mean predictions from contrast and absolute models are close because baseline components are linearly absorbed.

The contrast-selective controller beat the absolute-selective controller by `+0.001357`, but the interval crossed zero. Thus the intended noise-reduction/contrast advantage remains unproven. C8 also shows no superiority over `absolute_mean_eb`; if anything, the point estimate is slightly negative.

## Scientific interpretation

FMRB-4 is more informative than a simple failure, but it is not validation of adaptive financial research intelligence:

1. There is a positive point signal for continual contextual adaptation over a fixed lambda baseline.
2. That signal is smaller than the pre-registered practical margin at the conservative lower endpoint, so practical value is unresolved.
3. Semantic context, contrast-specific noise reduction, and uncertainty-selective superiority all remain inconclusive.
4. The uncertainty rule ranks accepted versus rejected opportunities in a descriptively sensible direction, but the frozen threshold is too costly and does not reduce adverse tails.
5. Adaptation is concentrated in a low-dimensional lambda family; it is not evidence of broad hypothesis generation.
6. Winner's curse is still the dominant measurement obstacle.

The result therefore does not justify escalating toward trading, paper trading, or claims of financial superintelligence. It also does not justify abandoning adaptive research. It identifies a specific unresolved mechanism: how a research system should decide when episode-specific evidence is strong enough to justify deviation from a robust baseline.

## Independent-review-driven limitation statement

The independent review was correct that the implementation did not structurally enforce identical support across contrasts before evaluation. For the official evidence, exhaustive post-hoc audit shows complete support, no duplicates, no quarantined rows, and no missing validation months. Therefore this limitation did not affect the archived outcome.

Nevertheless, future benchmark implementations should enforce the intended support invariant before inference rather than relying on post-hoc verification. That must be done in a new preregistration/freeze cycle, not by rewriting the completed FMRB-4 outcome.

## Consequence for the next iteration

The next scientific question should not be “did FMRB-4 win?” It did not win under its frozen definition. The better question is:

> Can experience itself teach a research system when transfer is likely to help, when it is likely to hurt, and when abstention is the scientifically correct action?

The user-supplied independent review proposes exactly this direction: selective transfer with frozen experience levels, strong fixed/local/scrambled-memory controls, a cap on negative transfer, and evaluation of whether benefit grows with experience. This is a hypothesis for a new preregistered benchmark, not an experiment already run and not a post-hoc modification of FMRB-4.

External research points in the same direction:

- selective-classification/reject-option literature treats abstention as a risk-coverage tradeoff, not as an automatically beneficial uncertainty filter;
- forecast-combination literature warns that estimated best-model selection is fragile under noise and often requires shrinkage, subset averaging, or simple robust combinations;
- meta-learning and transfer literature warns of negative transfer when task relatedness is inferred incorrectly;
- closed-loop scientific-discovery benchmarks increasingly evaluate belief updating, hypothesis discrimination, experiment design, and predictive reasoning separately rather than final accuracy alone.

A next benchmark should therefore measure whether MarketZero becomes a better **experimental designer**, not merely whether it selects among a fixed menu slightly better. Any such benchmark requires a new preregistration, fresh validation evidence, and explicit negative-transfer/abstention controls. FMRB-4 validation assets are burned for unseen-validation claims.

No trading, paper-trading readiness, economic alpha, or financial superintelligence is implied by this result.
