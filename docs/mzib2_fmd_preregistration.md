# MZIB-2 Finite-Model Discrimination Preregistration

**Protocol version:** `MZIB2-FMD-SCIENCE-v1.0`  
**Status:** pre-implementation scientific freeze draft  
**Date:** 2026-12-21  
**Research boundary:** research-only synthetic benchmark. It authorizes no trading, no market claim, no claim of general artificial intelligence, and no claim of cross-episode research-policy learning.

## 1. Scientific question

Does access to the actual outcomes of earlier experiments improve the selection of later experiments when the hidden truth belongs to one of several competing predictive representations?

This is a level-2 experiment-selection question. It is not evidence by itself for:

1. cross-episode research-policy learning;
2. cumulative scientific memory;
3. discovery of previously unspecified questions;
4. financial alpha or paper-trading readiness.

The benchmark is motivated by a failure of the earlier fixed-basis hidden-law benchmark: when the final estimator is restricted to a known correct basis, outcome-independent geometry can already be close to optimal. In this benchmark, identifying the correct representation can change the final predictive model.

## 2. Development history and anti-selection-bias statement

Development-only pilots indicated that naive residual acquisition was harmful and that weak geometric controls can overstate adaptive benefit. A stronger validation-integrated Bayesian geometry control closed much of the apparent predictive gap. The present benchmark therefore uses that stronger control rather than the weaker baseline.

Noise strata were chosen before official validation to include low, moderate, and high noise rather than only the regime most favorable to outcome feedback. Results will be reported separately by stratum as well as pooled. The primary pooled estimand can therefore fail even if one stratum favors adaptation.

No validation outcome has been generated or inspected. Development outcomes may not be used to alter this document after the implementation freeze hash is computed.

## 3. Hidden worlds

Input domain: independent uniform `x ∈ [-1,1]^4`.

Four model classes:

1. `linear`;
2. `interaction`;
3. `hinge`;
4. `sine`.

### 3.1 Exact basis functions

For input `x=(x0,x1,x2,x3)`:

- `linear`: `[1, x0, x1]`
- `interaction`: `[1, x0*x1, x0*x2]`
- `hinge`: `[1, max(x0,0), max(x1,0)]`
- `sine`: `[1, sin(pi*x0), sin(pi*x1)]`

Each model has three coefficients. Coefficients are drawn independently from `Normal(0, tau^2)` with `tau=0.8`.

### 3.2 Noise strata

Three fixed noise standard deviations:

- low: `sigma=0.20`, validation episodes `0..255`;
- medium: `sigma=0.35`, validation episodes `256..511`;
- high: `sigma=0.55`, validation episodes `512..767`.

The noise standard deviation for an episode is used both to generate observations and in Bayesian model inference. This known-noise simplification is part of the benchmark scope and applies equally to all arms.

### 3.3 Balanced model assignment

Within each validation noise stratum there are exactly 64 episodes of each model class. The order is a hidden deterministic permutation generated from the validation root. Development uses the same construction with 8 episodes per model per stratum (96 development episodes total).

### 3.4 Degenerate-signal rejection

For each episode, a coefficient vector is rejected if the centered RMSE scale of the noiseless signal on the fixed public reference input grid from section 5.1 is below `0.05`. At most 64 coefficient draws are attempted. If all fail, the deterministic fallback coefficient vector is `[0, 0.8, 0]`. The draw count and fallback flag are evidence fields.

## 4. Experimental episode

Each episode has query budget `48`.

The first four query points are a fixed causal initial design shared by all arms. For query indices 4 through 47, each policy receives the same episode-specific candidate pool of 48 uniform input points per query index. Candidate pools are independent of outcomes and policy choices.

Observation noise is a pre-committed standard-normal stream multiplied by the episode noise scale. For paired counterfactual evaluation, the same noise draw index is used across arms at the same query index. This pairing is a variance-reduction device and does not provide future information.

The final estimator for every non-oracle arm is Bayesian posterior model averaging over the four model classes using the actual outcomes selected by that arm. Oracle acquisition may use hidden model identity only for query selection, never to alter the final estimator.

## 5. Bayesian inference

Each model has independent coefficient prior `Normal(0, tau^2 I)` with `tau=0.8` and known Gaussian observation noise. Posterior means, covariance matrices, marginal evidence, and posterior model probabilities use exact linear-Gaussian Bayesian updating.

The posterior predictive mean is the posterior-model-weighted mixture of model predictive means.

### 5.1 Exact reference distribution

The public reference input grid has exactly 2048 rows. It is generated once by PCG64 whose seed is the little-endian unsigned uint64 formed from the first 8 bytes of SHA256 of the exact UTF-8 string `mzib2-fmd-public-reference-v1`, then filled with independent uniform `[-1,1]^4` draws. It contains no episode-, phase-, or root-dependent information.

## 6. Experiment-selection arms

Five arms are evaluated counterfactually in every episode.

### 6.1 `random_fixed`

After the shared initial design, uses a pre-committed uniform random sequence. It does not use outcomes or candidate-pool scores.

### 6.2 `geometry_v`

Outcome-independent validation-integrated Bayesian geometry. For each model `m`, candidate `z`, posterior covariance `S_m`, reference input second-moment matrix `Gamma_m`, and noise variance `sigma^2`, the one-step integrated predictive-variance reduction is:

`z' S_m Gamma_m S_m z / (sigma^2 + z' S_m z)`.

The score is the uniform average over the four models. Because linear-Gaussian posterior covariance does not depend on outcome values, this arm uses no outcome feedback.

### 6.3 `outcome_discrim`

Uses posterior model probabilities and posterior predictive means computed from the true outcomes. Let `w_m` be model weights, `mu_m(x)` predictive means, and `mu_bar(x)=sum_m w_m mu_m(x)`. Define:

`disagreement(x)=sum_m w_m (mu_m(x)-mu_bar(x))^2`.

The acquisition score is:

`disagreement(x) + 0.15 * geometry_v(x)`.

The coefficient `0.15` is frozen. It is a heuristic development choice, not a theoretically derived constant, and this limitation will be reported.

### 6.4 `placebo_discrim`

Uses exactly the same acquisition computation as `outcome_discrim`, except the outcomes supplied to the acquisition posterior are deterministically permuted within the current episode history. The permutation stream depends only on root, phase, episode, and query index, never on outcome values. Final evaluation always uses the true outcomes.

This arm tests whether coupling feedback to the correct experimental coordinates matters, rather than merely adding outcome-shaped stochasticity or extra exploration.

### 6.5 `oracle_model`

Uses the hidden true model identity to select the candidate with the largest validation-integrated variance reduction for that correct model. It is a non-deployable ceiling/control and is excluded from PASS/FAIL efficacy claims.

## 7. Validation distribution and metrics

Each episode has 256 validation input points drawn uniformly and independently before evaluation. The same validation inputs are shared across arms within the episode.

Primary predictive error for an arm is noiseless normalized RMSE:

`sqrt(mean((prediction - signal)^2)) / sqrt(mean((signal - mean(signal))^2))`.

Secondary mechanism-identification metrics:

- posterior probability assigned to the true model;
- posterior loss `1 - posterior_true`;
- negative log posterior probability, clipped below at `1e-12` inside the logarithm;
- top-1 correctness.

## 8. Primary estimands

Episode-paired error differences:

- mechanism contrast: `error(placebo_discrim) - error(outcome_discrim)`;
- practical contrast: `error(geometry_v) - error(outcome_discrim)`.

Positive values mean outcome-coupled acquisition is better.

The primary pooled estimand is the simple mean over all 768 validation episodes. Because noise strata have equal size, this is also the equal-weighted stratum mean.

Minimum meaningful effect: `delta=0.005` normalized-RMSE units. This is the same practical scale used in prior MZIB analyses. It is a small but non-negligible improvement in predictive fit; smaller effects may be real but are not sufficient for practical promotion.

## 9. Bootstrap analysis

Use stratified episode bootstrap: resample episodes with replacement within each noise stratum, preserving 256 episodes per stratum, and compute pooled mean contrasts. Use 20,000 bootstrap draws and fixed analysis seed `2026122201`.

Report percentile 95% intervals (`2.5%`, `97.5%`) for both primary contrasts and all secondary endpoints.

## 10. PASS, FAIL, and INCONCLUSIVE rules

For each contrast separately:

- contrast PASS: lower 95% bootstrap bound is strictly greater than `delta`;
- contrast FAIL: upper 95% bootstrap bound is strictly less than `delta`;
- otherwise contrast INCONCLUSIVE.

Overall benchmark decision:

- **PASS:** both mechanism and practical contrasts PASS.
- **FAIL:** the mechanism contrast FAILS, regardless of the practical contrast, because the central question is whether correct outcome coupling has meaningful incremental value.
- **INCONCLUSIVE:** every other outcome.

Secondary descriptive labels must be reported without changing the overall decision:

- `MECHANISM_ONLY` if mechanism passes but practical does not;
- `PRACTICAL_UNATTRIBUTED` if practical passes but mechanism does not;
- `REGIME_DEPENDENT` if stratum-specific effects materially differ in sign or magnitude.

A FAIL under this benchmark does not prove outcome feedback is useless in all environments. A PASS does not prove cross-episode learning, broad market value, or financial intelligence.

## 11. Null/control expectations

The following are diagnostic, not pass criteria:

- `random_fixed` should usually be worse than geometry and adaptive methods;
- `oracle_model` is descriptive and may not dominate because it optimizes correct-model parameter estimation rather than model discrimination;
- placebo acquisition should not systematically outperform true feedback on average;
- stratum-specific heterogeneity must be reported, not hidden.

## 12. Causality and information boundaries

All stochastic streams are deterministic functions of root, phase, episode, stream role, stream id, and index. Candidate pools, validation inputs, noise streams, placebo permutations, coefficients, initial designs, and random-fixed designs must be independent of arm outcomes.

`geometry_v` must be exactly invariant to permuting observed outcomes when inputs are held fixed. `outcome_discrim` must not access future outcomes, hidden coefficients, hidden true model identity, validation outputs, or other episodes. The oracle may access true model identity only through a clearly separated oracle interface.

## 13. Evidence and validation rules

Evidence is gzip-compressed canonical JSONL. It must include enough rows to replay every query choice and final metric exactly. It must include stream commitments, coefficient-draw counts, fallback flags, model assignments, noise stratum, arm metrics, and step decisions.

Official validation caps:

- wall-clock at payload serialization: at most 3 hours;
- compressed evidence plus analysis sidecars: at most 100 MiB;
- validation episodes exactly 768;
- no top-up validation under this protocol.

A private 256-bit validation root must be generated outside the repository with owner-only permissions as exactly 64 lowercase hexadecimal characters. Only the SHA256 of those exact characters, without trailing newline, and public metadata may be committed before validation. The private root must never be printed, committed, or included in evidence.

## 14. Development/validation separation

Development uses public root `mzib2-fmd-development-root-v1` and exactly 96 episodes. Development integrity tests must verify deterministic replay, information boundaries, stream independence, evidence validation, balanced schedules, fallback behavior, and resource projections.

Official validation may start only after:

1. implementation freeze;
2. development evidence generation and exact replay;
3. all integrity tests pass;
4. validation root commitment is publicly recorded;
5. analysis code is frozen.

## 15. Honest limitations

- The model set is finite and the true model is always in the set; this is cleaner than real science but less realistic.
- Observation noise scale is known to inference.
- Bayesian priors match the generative coefficient distribution.
- The adaptive acquisition coefficient `0.15` is heuristic.
- Validation is synthetic and cannot establish market alpha.
- Success here would at most support narrow outcome-dependent experiment selection in finite-model discrimination, not cross-episode learning or question discovery.
