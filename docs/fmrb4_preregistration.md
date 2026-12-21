# FMRB-4 Preregistration — contrast-aware selective financial meta-research

Protocol: `FMRB4-CONTRAST-SEL-v1.0`
Date frozen: 2026-12-21
Status: design freeze before implementation freeze, validation root generation, or validation outcomes

## 1. Scientific question

Can a financial meta-research controller use **paired experimental contrasts** to learn when a deviation from a strong fixed research policy is genuinely advantageous, and when the correct scientific decision is to abstain and keep the fixed policy?

FMRB-4 therefore tests a different mechanism from winner-take-all adaptive selection:

1. **Contrast measurement hypothesis.** Within an episode, every candidate research policy is evaluated against the same realized target noise. Modeling `reward(candidate) - reward(fixed baseline)` uses pairing as a control variate and should be more informative than modeling noisy absolute rewards independently. This follows the control-variate tradition in experimentation, including CUPED-style variance reduction.
2. **Selective scientific judgment hypothesis.** A better financial scientist must know when evidence is insufficient. The controller may deviate from the fixed policy only when the shrunken estimated contrast is positive; otherwise it abstains and uses the fixed policy. This follows selective-classification/reject-option logic: usefulness depends on both the quality of covered decisions and the decision not to act.
3. **Structured hypothesis-calibration hypothesis.** The main action family varies the strength of market-neutralization in short-term reversal research. This tests whether the controller can calibrate a continuous scientific hypothesis — how much market exposure to remove — rather than merely copy the last noisy winner.

This benchmark tests predictive research-program selection only. It does not test trading execution, portfolio construction, market impact, risk management, profitability, or paper-trading readiness.

## 2. Why FMRB-4 is not a repeat of FMRB-3

The official FMRB-3 result was `FAIL-PRACTICAL`. Its mechanism diagnostics showed that the adaptive controller learned to prefer combination-like actions but did not know when deviation from the fixed combination was beneficial. Post-validation diagnostics on the already-burned FMRB-3 panel also showed that paired action-minus-baseline contrasts had higher split-half reliability than absolute rewards. That evidence is exploratory and is not reused as validation evidence.

FMRB-4 changes the scientific object accordingly:

- model the contrast against a strong fixed baseline directly;
- use shrinkage and fallback/abstention instead of always selecting a winner;
- retain absolute-reward and placebo controllers as strong controls so the contrast transformation can itself be falsified;
- use a long causal pre-validation memory instead of an artificial cold start.

The use of pre-validation memory is deliberate, not a loophole. A real financial scientist does not forget all pre-existing asset-specific evidence at the validation boundary. Validation remains temporally unseen: no outcome from 2024-01 onward has been generated, inspected, or used in this design.

## 3. Development assets

The 50 existing public development equities are retained and excluded from validation:

`AAPL, ABBV, ADBE, AMD, AMZN, AVGO, BA, BAC, C, CAT, COP, COST, CRM, CSCO, CVX, DE, DIS, GE, GOOGL, GS, HD, HON, IBM, INTC, JPM, KO, LLY, MA, MCD, META, MRK, MS, MSFT, NFLX, NKE, NVDA, ORCL, PEP, PFE, PG, QCOM, SBUX, SLB, TGT, TMO, UNH, V, WFC, WMT, XOM`

Development assets are used for implementation integrity tests and as additional causal memory. They are never scored as validation episodes.

## 4. Validation cohort

The validation cohort is constructed from the S&P 500 membership snapshot in effect on 2023-12-18, before the validation start. The historical membership source is frozen in `data/fmrb4_design/sp500_historical_components_source.csv` (SHA256 `5e882cf7923667759726439a7ffcfee6432b52b83ca36f7419f5d530c2e29a48`). This avoids selecting assets by current post-validation index membership.

The cohort construction rules are outcome blind with respect to the validation window:

- exclude the 50 development assets;
- require at least 98% coverage of the final 252 SPY trading days before 2024-01;
- require positive OHLC and nonnegative volume in that training window;
- require median training dollar volume at least 5,000,000;
- require training daily log-return volatility at least 0.005;
- for duplicate economic share classes, keep the class with higher causal training dollar volume;
- do not use post-2024 continuity, post-2024 liquidity, post-2024 outcomes, or current index membership as eligibility criteria.

The outcome-blind audit is frozen in `data/fmrb4_design/candidate_quality_audit.csv` (SHA256 `47892f87fef54f6ff122aa70548eeea5ab9e6382a9feb16ba7e44e3de642d84b`). The exact 421 validation assets are frozen in `data/fmrb4_design/validation_assets.json` (SHA256 `a897b21f50e559e14f5341b5d02e0b9813761a0e9f0a7c541850f4c1f496c8dc`). No asset may be added, removed, substituted, or reweighted after this freeze.

Validation episodes are calendar months from 2024-01 through 2026-11 inclusive, giving at most 14,735 asset-month episodes. Episodes with insufficient valid observations remain missing rather than being imputed. Cohort provenance is frozen in `data/fmrb4_design/cohort_construction_provenance.json` (SHA256 `8eec6b09ccd77f575b939e10ee08ff8608ebd7276c272918c9a7a337b2bfcb36`).

### Survivorship and data-availability limitation

Some historical constituents or delisted securities are unavailable through the public Yahoo feed. The estimand is therefore conditional on available public price history and is not a point-in-time investable-universe claim. This limitation affects interpretation as financial evidence, but it does not create post-2024 outcome access: eligibility uses only pre-2024 data and frozen ex-ante membership.

## 5. Market reference and target

Let `r_i(t)` be the one-day log return of asset `i` at time `t`, and let `m(t)` be the equal-weight mean one-day log return across available validation assets. The market reference is causal when used in features because only returns at or before time `t` are used.

The predictive target for a prediction made at time `t` is

`y_i(t+1) = r_i(t+1) - m(t+1)`.

This is a reference-excess predictive outcome, consistent with the FMRB crypto benchmarks. It is an outcome construction, not a feature leak: the controller never observes the target before episode completion.

## 6. Structured market-neutralization actions

Define the trailing 20-day asset log return `R20_i(t)`, the trailing 20-day reference log return `M20(t)`, and the rolling 60-day beta `beta_i(t)` of asset returns to reference returns. All are causal at close `t`.

For `lambda` in `{0.00, 0.25, 0.50, 0.75, 1.00, 1.25}`, the structured reversal action is

`signal_lambda_i(t) = -[R20_i(t) - lambda * beta_i(t) * M20(t)]`.

Action names are `lam0p0`, `lam0p25`, `lam0p5`, `lam0p75`, `lam1p0`, and `lam1p25`.

`lam1p0` is the primary fixed baseline. It is both the canonical full market-adjustment policy and the best fixed lambda policy in the strictly pre-2024 development/training evidence used to design this protocol. A `fixed_best_pre2024` control is also retained; if it selects the same action, that duplication is reported rather than hidden.

## 7. Additional hypothesis actions

Three simple literature-motivated alternatives remain in the menu so the controller must actively abstain from weak or noisy hypotheses rather than being given only near-optimal choices:

1. `rev5 = -R5`
2. `closepos_rev = -close_position`
3. `overnight_rev = -overnight_gap`

The complete action menu therefore has nine actions: six lambda actions plus these three alternatives.

## 8. Feature formulas

Rolling context and signal windows use trading-day counts. Rolling beta, correlation, volatility, autocorrelation, median dollar volume, and reference volatility require at least 40 observations in their 60-day windows. `R5` and `R20` are log close-to-close returns over 5 and 20 trading days. `M20` is the rolling sum of the last 20 daily reference log returns. `close_position = (close - low) / (high - low)`, with a zero-range day treated as 0.5. `overnight_gap = log(open_t / close_{t-1})`. Missing values remain missing.

## 9. Episode reward

For each asset/month episode:

- prediction timestamps are strictly inside the calendar month;
- the final trading timestamp of the month is excluded as a prediction timestamp so every next-day target close is inside the completed episode;
- reward is the Spearman rank correlation between causal action predictions and realized reference-excess next-day targets;
- at least 15 finite paired observations are required;
- missing or constant signals produce missing rewards, not zero rewards.

Rank IC is a predictive research metric, not economic return.

After an episode completes, rewards for **all nine actions** become complete ex-post causal feedback for later months. There is no artificial censorship of unchosen-action outcomes.

Pre-validation memory consists of monthly episodes from 2019-01 through 2023-12, with rows missing naturally when an asset lacks sufficient causal history. Development assets continue to generate causal memory rows during 2024-2026 but are never scored as validation episodes. `fixed_best_pre2024` is computed once from strictly pre-2024 memory and then held fixed for the whole validation window.

## 10. Causal context vector

At each episode start, context uses only data through the final completed trading day before the month:

1. `ctx1`: log median dollar volume over 60 trading days
2. `ctx2`: 60-day asset return volatility
3. `ctx3`: 60-day beta to the reference return
4. `ctx4`: 60-day correlation to the reference return
5. `ctx5`: 60-day lag-one return autocorrelation
6. `ctx6`: 60-day reference-return volatility

Missing contexts remain missing and are never imputed with future information.

## 11. Contrast transformation

For non-baseline action `a`, episode `e`, and baseline `b = lam1p0`, the contrast reward is

`d_e(a) = reward_e(a) - reward_e(b)`.

Contrast rows are defined only when both rewards are finite. Pairing is the central measurement design: episode-specific target noise common to both actions is partially cancelled before learning.

## 12. Policies

Frozen fixed controls:

- `fixed_lam1`: always `lam1p0`
- `fixed_best_pre2024`: fixed action with the best strictly pre-2024 causal memory mean
- `uniform`: uniform random full-menu action, root-seeded

Contrast-aware controllers:

- `contrast_within_shrunk`: asset-specific shrunken mean contrast without context
- `contrast_mean_hard`: contextual ridge contrast with legacy fixed asset-residual shrinkage, selecting the largest positive mean contrast and otherwise abstaining
- `contrast_mean_eb`: contextual ridge contrast with empirical-Bayes asset-residual shrinkage, selecting the largest positive mean contrast and otherwise abstaining
- `contrast_selective_eb`: primary adaptive controller; same mean model as `contrast_mean_eb`, but a deviation is allowed only when the posterior signal-to-noise ratio is at least 1.0
- `contrast_placebo_selective_eb`: same as `contrast_selective_eb`, except memory contexts are permuted with root-derived month-specific seeds

Absolute-reward controls:

- `absolute_mean_eb`: contextual ridge on absolute action rewards with empirical-Bayes asset-residual shrinkage, selecting the largest estimated absolute reward
- `absolute_selective_eb`: independent absolute-reward models compared with the baseline using independent uncertainty estimates and the same signal-to-noise threshold, without using paired-contrast noise reduction

For all contrast mean/selective controllers, the candidate action is the non-baseline action with the largest positive estimated contrast. If that candidate does not pass the policy's evidence rule, the policy abstains and selects `lam1p0`.

`contrast_within_shrunk` uses the simple deterministic shrinkage `count / (count + 4)` applied to each asset's mean contrast, centered at zero. `contrast_mean_hard` uses the legacy fixed residual shrinkage denominator `count + 6` exactly as in FMRB-3. These simple controls are not the primary architecture; their fixed constants are retained only for comparability. Ties are broken deterministically from the validation root; `uniform` uses the same root-seeded sequence for every policy evaluation replication.

## 13. Contextual ridge, empirical Bayes, and selective uncertainty

Feature scaling is anchored to all strictly pre-2024 causal memory rows, including validation assets' pre-validation history and development assets. This coordinate system is fixed before validation. Validation outcomes may enter regression memory only after their episodes complete, but they do not move the feature coordinate system.

For each action or contrast action, ridge regression with alpha 25 is fitted on causally available rows. Residual asset effects are shrunk using the unbalanced one-way random-effects moment approximation used in FMRB-3:

- `sigma_a^2` is the pooled within-asset residual variance;
- `tau_a^2` is the nonnegative method-of-moments latent asset-effect variance;
- asset adjustment is `[n_ia tau_a^2 / (n_ia tau_a^2 + sigma_a^2)] m_ia`;
- if a variance component is unavailable, the adjustment is zero rather than invented.

For `contrast_selective_eb`, uncertainty has two disclosed approximations:

1. contextual mean uncertainty uses the standard ridge sandwich covariance under a homoskedastic independent-row approximation;
2. asset random-effect posterior variance is `1 / (n_ia / sigma_a^2 + 1 / tau_a^2)` when both variance components are finite and positive. A new asset receives prior variance `tau_a^2`.

Ridge features are standardized with the fixed pre-2024 scaling means and standard deviations and clipped to [-3, 3]. The intercept is unpenalized. If `X` is the augmented design matrix, `P` the penalty matrix, and `A = X'X + P`, the coefficient covariance approximation is `sigma_r^2 A^-1 X'X A^-1`, where `sigma_r^2` is the residual sum of squares divided by `n - tr(A^-1 X'X)`, floored at one degree of freedom.

The total selective variance is the sum of those two terms. The selective statistic is `z = posterior_mean_contrast / sqrt(total_variance)`. A deviation requires positive posterior mean and `z >= 1.0`. This is an approximate one-sided 84% posterior-confidence rule, not exact Bayesian inference. Dependence across assets and months, ridge bias, in-sample residual optimism, and uncertainty in `sigma_a^2` and `tau_a^2` are not fully represented.

The same formula is applied to absolute rewards for `absolute_selective_eb`, except action-minus-baseline means and variances are formed from independently fitted absolute models. This control deliberately does not use the covariance information exploited by the paired-contrast representation; using that covariance would be equivalent to contrast modeling.

The placebo controller permutes memory contexts within action using root-derived month-specific seeds. Placebo residuals remain in the permuted world; validation contexts never alter the fixed coordinate system.

## 14. Primary contrasts

All policy comparisons are paired on exactly the same eligible validation asset/month episodes:

- `C1 = fixed_lam1 - uniform`
- `C2 = contrast_mean_eb - fixed_lam1`
- `C3 = contrast_selective_eb - contrast_mean_eb`
- `C4 = contrast_selective_eb - contrast_within_shrunk`
- `C5 = contrast_selective_eb - absolute_selective_eb`
- `C6 = contrast_selective_eb - contrast_placebo_selective_eb`
- `C7 = contrast_selective_eb - fixed_lam1`
- `C8 = contrast_selective_eb - absolute_mean_eb`

`C7` is the primary practical adaptive contrast. `C5` tests whether paired-contrast noise reduction adds value relative to an absolute-reward controller with the same selective architecture. `C6` tests semantic context against placebo. `C4` tests whether context adds value beyond shrunken asset-specific memory. `C8` tests whether uncertainty-selective contrast adaptation is actually superior to the strongest plain mean-based adaptive control rather than merely being more complicated.

The practical margin remains `delta = 0.005` average monthly rank-IC improvement. It is deliberately not lowered for equities.

## 15. Inference

Inference uses the conservative dependence-sensitivity envelope established in FMRB-2 and FMRB-3:

1. asset-cluster bootstrap;
2. contiguous non-overlapping three-month block bootstrap, preserving a final partial block;
3. joint asset-by-month-block bootstrap;
4. conservative interval equal to the outer envelope of those intervals.

Bootstrap replicate count is 10,000 and is seeded deterministically from the private validation root.

This is not exact finite-sample inference. It does not re-simulate counterfactual adaptive trajectories and cannot fully eliminate dependence from persistent common market shocks. These limitations must appear in the final analysis.

## 16. Frozen decision rules

Let `lo(C)` and `hi(C)` denote conservative interval endpoints.

### Decision axes

- Practical adaptation: `PASS` if `lo(C7) > delta`; `FAIL-HARM` if `hi(C7) < 0`; `FAIL-PRACTICAL` if `hi(C7) < delta` but not `FAIL-HARM`; otherwise `INCONCLUSIVE`.
- Semantic context: `PASS` if `lo(C6) > 0`; `FAIL` if `hi(C6) < 0`; otherwise `INCONCLUSIVE`.
- Paired-contrast increment: `PASS` if `lo(C5) > 0`; `FAIL` if `hi(C5) < 0`; otherwise `INCONCLUSIVE`.
- Selective superiority over plain adaptation: `PASS` if `lo(C8) > 0`; `FAIL` if `hi(C8) < 0`; otherwise `INCONCLUSIVE`.
- Uncertainty-selective increment over contrast mean adaptation: `PASS` if `lo(C3) > 0`; `FAIL` if `hi(C3) < 0`; otherwise `INCONCLUSIVE`.

### Overall decision

- `PASS-CONTRAST-SELECTIVE-ADAPTATION` if `lo(C7) > delta`, `lo(C6) > 0`, `lo(C5) > 0`, and `lo(C8) > 0`.
- `FAIL-HARM` if `hi(C7) < 0`.
- `FAIL-PRACTICAL` if `hi(C7) < delta` and the case is not `FAIL-HARM`.
- otherwise `INCONCLUSIVE`.

This is deliberately strict. A merely positive selective policy is not enough if a simpler mean-based adaptive controller dominates it or if the same selective benefit is available without paired-contrast noise reduction.

No top-up validation, seed replacement, benchmark tuning, or post-hoc acceptance-criteria change is permitted after the official validation outcome is generated.

## 17. Development evidence already inspected

Only strictly pre-2024 outcomes were used for feasibility. A causal walk-forward development check over 2022-01 through 2023-12, with memory beginning in 2019 and episode-boundary-correct rewards, produced approximately:

- `contrast_mean_hard - fixed_lam1`: +0.00694 mean monthly rank IC
- `contrast_mean_eb - fixed_lam1`: +0.00682
- `contrast_within_shrunk - fixed_lam1`: +0.00126
- `contrast_placebo mean EB - fixed_lam1`: +0.00265
- `absolute_mean_eb - fixed_lam1`: +0.00684
- `contrast_selective_eb(z=1) - fixed_lam1`: +0.00587
- `absolute_selective_eb(z=1) - fixed_lam1`: +0.00398

These are training-period development diagnostics, not validation evidence. Two facts are explicitly adverse to the new mechanism and therefore must not be hidden: plain mean-based adaptation was stronger than z-selective adaptation in this training window, and absolute mean adaptation nearly matched contrast mean adaptation. The benchmark therefore requires superiority over both absolute-selective and absolute-mean controls rather than assuming the contrast/uncertainty mechanism is necessary.

No outcome from 2024-01 through 2026-11 has been generated or inspected as of this freeze.
