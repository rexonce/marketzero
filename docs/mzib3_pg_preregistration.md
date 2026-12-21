# MZIB-3 preregistration: posterior-weighted prediction-oriented geometry ablation

## 1. Scientific question

MZIB-2 showed that outcome-coupled model disagreement improved model identification relative to placebo, but did not establish practical predictive superiority over strong validation-integrated geometry. A missing control was posterior-weighted geometry: a coherent outcome-aware design can use observed outcomes to weight model-specific validation-integrated variance reduction without using committee disagreement at all.

The present benchmark asks two narrower questions:

1. Does posterior-weighted prediction-oriented geometry provide measurable value from outcome feedback compared with fixed equal-weight geometry?
2. Does explicit posterior model disagreement add predictive value beyond posterior-weighted geometry?

This is still within-episode adaptive experiment selection. It is not cross-episode research-policy learning, question discovery, market alpha, or financial superintelligence.

## 2. Literature motivation

Prediction-oriented Bayesian active learning (Bickford Smith et al., 2023, *Prediction-Oriented Bayesian Active Learning*, arXiv:2304.08151) shows that parameter/model information gain such as BALD can be misaligned with predictive performance because it lacks a target input distribution. EPIG instead measures expected information gain in predictions at inputs drawn from the target distribution.

Posterior-weighted validation-integrated geometry in this benchmark is not full EPIG. It is a tractable Gaussian variance-reduction component of prediction-oriented design: for each model it integrates expected posterior predictive variance reduction over the public target input distribution, then weights models by their outcome-dependent posterior probabilities. The disagreement arm adds a heuristic between-model predictive disagreement term. The benchmark tests whether that heuristic adds anything beyond the simpler coherent geometry control.

## 3. Generative world family

The finite-model family is inherited from MZIB-2 for comparability:

- input dimension 4, inputs uniform in `[-1,1]^4`;
- model classes `linear`, `interaction`, `hinge`, `sine` with the same basis functions as MZIB-2;
- coefficient prior `Normal(0, 0.8^2)` independently for three coefficients;
- Gaussian observation noise with known per-stratum scale;
- noise strata: low `sigma=0.20`, medium `sigma=0.35`, high `sigma=0.55`.

The true model is always inside the finite model set. This is intentionally cleaner than real science and is a limitation.

## 4. Episode allocation

Validation uses exactly 768 episodes:

- episodes `0..255`: low noise;
- episodes `256..511`: medium noise;
- episodes `512..767`: high noise.

Within each validation stratum there are exactly 64 episodes of each model class. The order is a hidden deterministic permutation generated from the validation root. Development uses the same construction with 8 episodes per model per stratum, exactly 96 episodes.

For each episode, coefficients are rejected if centered RMSE signal scale on the fixed public reference grid is below `0.05`. At most 64 draws are attempted. If all fail, fallback coefficients are `[0, 0.8, 0]`. Draw count and fallback flag are evidence fields.

## 5. Public target/reference distribution

The public reference input grid has exactly 2048 rows, generated once by PCG64 whose seed is the little-endian unsigned uint64 formed from the first 8 bytes of SHA256 of the exact UTF-8 string `mzib3-pg-public-reference-v1`, then filled with independent uniform `[-1,1]^4` draws. It contains no episode-, phase-, or root-dependent information.

`GAMMA_m` is the mean outer product of basis features for model `m` on this fixed public reference grid. It represents the target predictive input distribution for geometry. Validation inputs are fresh episode-specific random inputs used only for final evaluation, never by acquisition.

## 6. Query protocol

Each episode has query budget 48.

The first four query points are a fixed causal initial design shared by all arms. For query indices 4 through 47, each adaptive policy receives the same episode-specific candidate pool of 48 uniform input points per query index. Candidate pools are independent of outcomes and policy choices.

The same realized target query-noise sequence is used across arms for comparability. Because arms choose different inputs, this does not mean the same noise realization would have occurred in nature; it is a paired stochastic simulation control. The ghost control additionally uses an independent donor query-noise stream only for donor acquisition outcomes, never for final target outcomes.

## 7. Inference

Each model is fit by exact Bayesian linear-Gaussian regression with prior `Normal(0, 0.8^2 I)` and known noise scale. Model posterior weights are proportional to exact marginal likelihoods with equal prior model probabilities. Final prediction for every non-oracle arm is Bayesian model averaging under the posterior weights.

Inference noise scale equals the true generative noise scale. This matches the generative prior and is a limitation.

## 8. Arms

### 8.1 `random_fixed`

After the shared initial design, query points come from a pre-generated fixed uniform random design. This arm is a weak sanity control only.

### 8.2 `fixed_geometry`

For each model, compute validation-integrated posterior predictive variance reduction on the public target distribution. Average the four model-specific reductions with fixed equal weight `1/4`, independent of outcomes. Select the candidate with maximum score.

This is the strong outcome-independent geometry control corresponding to MZIB-2 `geometry_v`.

### 8.3 `posterior_geometry`

Compute the same model-specific validation-integrated variance reductions, but weight them by current posterior model probabilities derived from observed outcomes. Select the candidate with maximum posterior-weighted score.

This is the central coherent outcome-aware control. It uses no explicit committee/disagreement acquisition term.

### 8.4 `posterior_disagreement`

Compute posterior predictive means for each model at each candidate. Let `disagreement(x)` be posterior-weighted variance of model predictive means at that candidate. Select the candidate maximizing:

`disagreement(x) + 0.15 * posterior_geometry(x)`.

The coefficient `0.15` is retained only for continuity with MZIB-2. It is heuristic and not theoretically derived. This limitation is frozen and must be reported.

### 8.5 `ghost_posterior_geometry`

This is an independent-world replay control. For each target episode, privately draw one donor world from the same model family and noise stratum with fresh independent coefficients and an independent donor query-noise stream. Share only exogenous design inputs: the fixed initial design and candidate pools. At every adaptive query, fit the acquisition-only posterior to donor outcomes at the coordinates selected so far, then use the same posterior-weighted geometry acquisition rule as `posterior_geometry` to select the next coordinate. Target outcomes never influence this selection path. Final evaluation always uses the true target outcomes at those replayed coordinates.

Under iid target/donor coefficient draws conditional on model family and exogenous design streams, the replay path has the same marginal design distribution as a posterior-geometry path but is independent of target-specific coefficient/noise responses. Because donor and target share the true model family, this control is given family-level information by construction. It tests episode-specific coupling within family, not the value of identifying the family itself. Donor coefficients, donor noise, and donor acquisition outcomes are evaluator controls, not deployable free data; this limitation and interpretation must be reported.

### 8.6 `oracle_model`

Uses the hidden true model identity to select the candidate with the largest validation-integrated variance reduction for that correct model. It is non-deployable and descriptive only. It is not a strict ceiling because final prediction remains Bayesian model averaging and because correct-model parameter design is not necessarily optimal for model discrimination.

## 9. Validation distribution and metrics

Each episode has 256 validation input points drawn uniformly and independently before evaluation. The same validation inputs are shared across arms within the episode.

Primary predictive error is noiseless normalized RMSE:

`sqrt(mean((prediction - signal)^2)) / sqrt(mean((signal - mean(signal))^2))`.

Secondary mechanism-identification metrics:

- posterior probability assigned to the true model;
- posterior loss `1 - posterior_true`;
- negative log posterior probability, clipped below at `1e-12` inside the logarithm;
- top-1 correctness.

Secondary robustness diagnostics:

- median episode difference;
- 10% trimmed mean contrast;
- interquartile trimmed mean contrast;
- signal-scale-stratified results using episode validation signal scale `<0.1`, `[0.1,0.2)`, `[0.2,0.5)`, and `>=0.5`.

These robustness diagnostics are descriptive and do not alter the primary decision.

## 10. Primary estimands

Episode-paired error differences:

1. feedback value: `error(fixed_geometry) - error(posterior_geometry)`;
2. episode-specific coupling: `error(ghost_posterior_geometry) - error(posterior_geometry)`;
3. disagreement increment: `error(posterior_geometry) - error(posterior_disagreement)`.

Positive values mean the second named adaptive mechanism is better for the first two contrasts, and that explicit disagreement adds value for the third contrast.

Minimum meaningful effect: `delta=0.005` normalized-RMSE units. This is retained for continuity with prior MZIB analyses. Smaller effects may be real but are not sufficient for practical promotion.

## 11. Bootstrap analysis

Use stratified episode bootstrap: resample episodes with replacement within each noise stratum, preserving 256 episodes per stratum, and compute pooled mean contrasts. Use 20,000 bootstrap draws and fixed analysis seed `2026122301`.

Report percentile 95% intervals (`2.5%`, `97.5%`) for all primary contrasts, secondary identification contrasts, and secondary arm-level endpoint means.

## 12. PASS, FAIL, and INCONCLUSIVE rules

For each contrast separately:

- contrast PASS: lower 95% bootstrap bound is strictly greater than `delta`;
- contrast FAIL: upper 95% bootstrap bound is strictly less than `delta`;
- otherwise contrast INCONCLUSIVE.

Overall feedback decision:

- **PASS:** both feedback value and episode-specific coupling PASS.
- **FAIL:** either feedback value or episode-specific coupling FAILS.
- **INCONCLUSIVE:** every other outcome.

The disagreement increment is reported as a separate mechanism contrast with its own PASS/FAIL/INCONCLUSIVE label and does not change the overall feedback decision:

- if it PASSes, label `DISAGREEMENT_INCREMENT`;
- if it FAILs, label `NO_DISAGREEMENT_INCREMENT`;
- otherwise label `DISAGREEMENT_INCONCLUSIVE`.

Additional descriptive labels:

- `REGIME_DEPENDENT` if, for any primary contrast, stratum-specific means change sign or the largest absolute stratum mean is more than three times the smallest nonzero absolute stratum mean;
- `TAIL_SENSITIVE` if, for any primary contrast, the absolute difference between the untrimmed mean and 10% trimmed mean exceeds `delta`;
- `LOW_SIGNAL_UNSTABLE` if mean `posterior_geometry` normalized error in the `<0.1` validation-signal-scale group is more than twice that in the `>=0.5` group.

A FAIL does not prove outcome feedback is useless in all environments. A PASS does not prove cross-episode learning, market value, or financial intelligence.

## 13. Null/control expectations

Diagnostic expectations, not pass criteria:

- `random_fixed` should usually be worse than geometry-based methods;
- `oracle_model` may not dominate because it optimizes correct-model parameter estimation rather than prediction-oriented model-mixture learning;
- ghost posterior geometry should not systematically outperform correctly target-coupled posterior geometry when episode-specific feedback is useful;
- regime heterogeneity must be reported.

## 14. Causality and information boundaries

All stochastic streams are deterministic functions of root, phase, episode or stratum as specified, stream role, stream id, and index. Candidate pools, validation inputs, noise streams, donor coefficients, donor noise, coefficients, initial designs, and random-fixed designs must be independent of arm outcomes.

`fixed_geometry` must be exactly invariant to permuting observed outcomes when inputs are held fixed. `posterior_geometry` and `posterior_disagreement` must not access future outcomes, hidden coefficients, hidden true model identity, validation outputs, or other episodes. The oracle may access true model identity only through a clearly separated oracle interface.

The model-order stream commitment must use the stratum index, not the episode index. This corrects the metadata defect discovered in the frozen MZIB-2 archive.

## 15. Evidence and validation rules

Evidence is gzip-compressed canonical JSONL. It must include enough rows to replay every query choice and final metric exactly. It must include stream commitments, coefficient-draw counts, fallback flags, model assignments, noise stratum, arm metrics, and step decisions.

To reduce CPU-kernel-dependent bitwise drift, the development, replay, and validation entrypoints must set `OPENBLAS_CORETYPE=Nehalem` and `OPENBLAS_NUM_THREADS=1` before importing NumPy. Evidence metadata must record the active runtime OpenBLAS architecture, thread count, backend count, and threadpoolctl version detected after NumPy initialization, not merely requested environment variables. Exact replay remains a strict numerical-environment contract, not a claim of platform-independent floating-point equality.

Official validation caps:

- wall-clock at payload serialization: at most 3 hours;
- compressed evidence plus analysis sidecars: at most 100 MiB;
- validation episodes exactly 768;
- no top-up validation under this protocol.

A private 256-bit validation root must be generated outside the repository with owner-only permissions as exactly 64 lowercase hexadecimal characters. Only the SHA256 of the exact characters, without trailing newline, and public metadata may be committed before validation. The private root must never be printed, committed, or included in evidence.

## 16. Development/validation separation

Development uses public root `mzib3-pg-development-root-v1` and exactly 96 episodes. Development integrity tests must verify deterministic replay, information boundaries, stream independence, evidence validation, balanced schedules, fallback behavior, correct model-order commitments, and resource projections.

Official validation may start only after:

1. implementation freeze;
2. development evidence generation and exact replay;
3. all integrity tests pass;
4. validation root commitment is publicly recorded;
5. analysis code is frozen.

## 17. Honest limitations

- The true model is always inside the finite set.
- Noise scale and priors are correctly specified.
- Posterior-weighted geometry is a Gaussian variance-reduction approximation to prediction-oriented design, not full EPIG.
- The `0.15` disagreement coefficient is heuristic.
- The ghost control shares the true model family by construction, so the coupling contrast does not measure the value of model-family identification; it measures within-family episode-specific coupling.
- Normalized RMSE remains tail-sensitive for low-signal episodes.
- Synthetic validation cannot establish market alpha, cross-episode research learning, or question discovery.
