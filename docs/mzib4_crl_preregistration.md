# MZIB-4 cross-regime research-policy learning preregistration

Status: frozen before implementation validation, before generation of any private validation root, and before access to any validation outcome.

Protocol version: `MZIB4-CRL-SCIENCE-v1.0`

## 1. Scientific question

Can a research controller use scalar performance feedback from completed experiments to learn which strength of outcome-coupled experiment-selection feedback to use, when the latent research environment varies across programs but is persistent within each program?

This is a level-3 cross-episode research-policy-learning question. It is not a market-alpha, trading, question-discovery, or general-intelligence claim.

The benchmark corrects two specific limitations of MZIB-1:

1. MZIB-1 was stationary and noncontextual, so one fixed semantic policy could dominate the whole distribution.
2. MZIB-1 did not contain persistent latent regimes in which different feedback strengths are appropriate.

MZIB-3 supplied the level-2 mechanism menu: posterior-weighted validation-integrated experiment geometry. MZIB-4 does **not** retry or alter the MZIB-3 validation decision.

## 2. What this benchmark does not claim

Even a PASS establishes only narrow cross-episode empirical-mean adaptation in this synthetic finite-model distribution. It does not establish:

- cross-program transfer or cumulative meta-learning after controller memory reset;
- contextual scientific reasoning in general;
- discovery of previously unspecified questions;
- robustness under real market nonstationarity, costs, execution, or data contamination;
- financial alpha, paper-trading readiness, or superintelligence.

## 3. Research-only use constraint

All code, data, and evidence are research-only. No trading or live execution is authorized. Validation outcomes must not be used to tune the benchmark, controller, acquisition strengths, horizons, endpoints, or decision rules. A distinct future benchmark may use validation results as scientific evidence, but no top-up validation of this hypothesis is permitted.

## 4. Environment

### 4.1 Input and model library

Inputs are four-dimensional and uniform on `[-1,1]^4` unless otherwise stated. The inference library contains exactly the MZIB-3 models:

- `linear`: `[1, x0, x1]`
- `interaction`: `[1, x0*x1, x0*x2]`
- `hinge`: `[1, max(x0,0), max(x1,0)]`
- `sine`: `[1, sin(pi*x0), sin(pi*x1)]`

The coefficient prior is independent `Normal(0, 0.8^2)` in each model. Candidate coefficients are accepted only if their centered reference-grid signal scale is at least `0.05` on the same public 2048-point reference grid used by MZIB-3. If 64 draws fail, the deterministic fallback `[0,0.8,0]` is used and recorded.

### 4.2 Latent program regimes

Each research program has exactly one persistent latent regime. The controller is not told the regime.

1. `correct_gaussian`
   - true mean is one of the four finite-library models;
   - noise is Gaussian;
   - nominal noise scale `sigma=0.35`;
   - inference uses the correct finite library and noise scale.
2. `heavytail_noise`
   - true mean is one of the four finite-library models;
   - nominal noise scale `sigma=0.35`;
   - noise is a symmetric contaminated-Gaussian transformation defined below;
   - inference incorrectly assumes Gaussian noise.
3. `misspecified_mean`
   - true mean is one finite-library signal plus the fixed out-of-library component
     `0.65*(x0^2 - 1/3) + 0.45*sin(2*pi*x2)*x3`;
   - noise is Gaussian;
   - nominal noise scale `sigma=0.35`;
   - inference incorrectly omits the out-of-library component.
4. `low_noise_correct`
   - correctly specified finite-library Gaussian world;
   - nominal noise scale `sigma=0.10`;
   - included as a low-separation/simple-method-friendly regime rather than as a regime intended to favor adaptation.

These regimes were selected from documented development feasibility pilots because their policy orderings differed, while `low_noise_correct` had little policy separation. They are not validation outcomes. The exact regime definitions are frozen here before implementation validation.

### 4.3 Heavy-tail transformation

The underlying noise stream draws `z ~ Normal(0,1)`. For `heavytail_noise`, let

```text
u = Phi(z), clamped to [1e-12, 1-1e-12]
m = 5 if u < 0.05 or u > 0.95, otherwise 1
effective_noise = z*m/sqrt(3.4)
```

where `Phi` is the standard-normal CDF. For all other regimes, `effective_noise=z`. An observed outcome is true signal plus `sigma*effective_noise`. Because `Phi` is monotone, implementations may equivalently use the exact threshold form `m=5` when `abs(z)>1.6448536269514722` and `m=1` otherwise.

## 5. Program and episode structure

- validation: 128 independent programs, exactly 32 per regime;
- development: 16 independent programs, exactly 4 per regime;
- episodes per program: 192;
- final-quarter analysis window: episodes 144 through 191 inclusive;
- controller memory resets at the start of every program;
- the program is the independent statistical unit.

A single evaluator-generated schedule permutes exactly balanced regime assignments across programs. The schedule commitment is recorded in metadata. Model-family order within every program is a random permutation of exactly 48 occurrences of each of the four finite-library base models.

## 6. Low-level experiment episodes

Each episode has query budget 48:

1. the first four query coordinates are a fixed shared initial design;
2. the remaining 44 queries are selected independently within each policy path from matched candidate pools;
3. each candidate pool contains 48 uniform candidates;
4. all counterfactual policy paths in the same episode use the same initial design, validation inputs, feedback inputs, candidate pools, query-noise stream, feedback-noise stream, true coefficients, and regime;
5. only selected coordinates and resulting noisy outcomes may differ across policy paths.

## 7. Feedback-strength policy menu

The semantic menu contains four powers `p`:

- `p=0.0`: outcome-independent validation-integrated geometry;
- `p=0.5`: square-root-tempered posterior-weighted geometry;
- `p=1.0`: exact posterior-weighted geometry, matching the MZIB-3 posterior-geometry mechanism;
- `p=2.0`: sharpened posterior-weighted geometry.

For each candidate, let `G_m` be the validation-integrated Bayesian posterior covariance reduction under model `m`, using the same reference-grid second-moment matrix as MZIB-3. Let `w_m` be the exact Bayesian posterior model weight given the observations collected so far in that policy path. For power `p`, weights are formed as proportional to `w_m^p` and the acquisition score is `sum_m normalized_weight_m*G_m`. For `p=0`, this is exactly uniform model weighting. Ties select the lowest candidate index.

Final inference always uses the exact posterior-weighted finite-model mixture, regardless of acquisition power.

No random-query weak arm is included. Every menu item is a plausible strong or control research policy.

## 8. Feedback channel

After an episode completes, the controller receives only the scalar reward for the label it actually chose.

Feedback uses 1024 evaluator-generated feedback inputs and noisy feedback outcomes from the true world. The fitted exact posterior-mixture predictor for the chosen policy path is compared with those noisy outcomes. Because nominal noise variance is known to the inference procedure, the reward is a noise-adjusted unbiased-style estimate of negative normalized noiseless squared error rather than raw noisy NRMSE:

```text
noise_var = sigma^2
total_variance = mean((y_feedback - mean(y_feedback))^2)
adjusted_mse = mean((prediction - y_feedback)^2) - noise_var
reward = -adjusted_mse / total_variance
```

`total_variance` must be finite and exceed `1e-10`; otherwise the episode is invalid rather than silently clamped. Negative rewards are allowed because `adjusted_mse` can be positive or negative in finite samples. Higher reward is better. The controller does not receive feedback inputs, feedback rows, noiseless validation errors, unchosen counterfactual rewards, hidden regimes, true model identities, coefficients, root material, or future rewards.

The 1024-point feedback channel is deliberately more statistically reliable than a small holdout score. It models a research program receiving a careful benchmark evaluation after each completed experiment. Noise adjustment removes the predictable noise floor but does not reveal noiseless truth: finite-sample cross-terms and ratio noise remain.

## 9. Noiseless performance endpoint

The deployable-quality endpoint for every counterfactual policy is noiseless normalized RMSE on 256 validation inputs:

```text
error = RMSE(posterior_mixture_prediction - noiseless_true_signal)
        / centered_noiseless_validation_signal_scale
```

This endpoint is evaluator-only and is never shown to the controller.

## 10. Controllers

Semantic-policy fixed controls:

- `fixed_p0`
- `fixed_p05`
- `fixed_p1` — strong MZIB-3-style exact posterior baseline;
- `fixed_p2`

Label-based controls and learners:

- `uniform_random`: samples one of four labels uniformly each episode using evaluator-generated label draws;
- `sweep_then_greedy`: chooses labels 0,1,2,3 in the first four episodes, then always the lowest-numbered label tied for maximum empirical mean reward;
- `meta_epsilon`: identical initial sweep; thereafter explores with probability `epsilon=0.10` using evaluator-generated exploration slots and otherwise exploits the empirical-mean label with lowest-index tie-breaking;
- `fixed_label0`: always chooses label 0, controlling for arbitrary label position under permutation.

Non-deployable ceilings/descriptive references:

- `oracle_best_fixed`: the hindsight fixed semantic power with minimum mean noiseless validation error across all 192 episodes within that program;
- `oracle_per_episode`: the hindsight best power in each episode.

The semantic powers are randomly permuted onto labels 0–3 independently in every program. Learning controllers see labels only, never semantic identities. The permutation prevents memorizing a label-position shortcut.

## 11. Primary estimands

For every controller, compute mean noiseless validation error within episodes 144–191 for each program. The unit of analysis is the program mean.

Primary contrasts, stratified by regime:

1. practical value: `fixed_p1_error - meta_epsilon_error`
2. learning value: `uniform_random_error - meta_epsilon_error`

Positive values favor `meta_epsilon`. The minimum meaningful effect is `delta=0.005` noiseless normalized-RMSE units.

## 12. Bootstrap and decision rules

Use 20,000 stratified bootstrap draws over programs, with strata equal to the four regimes and seed `2026122401`. Bootstrap intervals are percentile 95% intervals unless otherwise stated.

For each primary contrast:

- contrast PASS: lower interval bound strictly exceeds `delta`;
- contrast FAIL: upper interval bound is strictly below `0`;
- otherwise INCONCLUSIVE.

Overall decision:

- PASS only if both primary contrasts PASS;
- FAIL if either primary contrast FAILS;
- otherwise INCONCLUSIVE.

No top-up, threshold revision, regime reweighting, selective endpoint, or post-hoc controller change is permitted.

## 13. Required secondary reporting

The analysis must report, without selective omission:

- per-regime controller errors and primary contrasts;
- cumulative mean error over all 192 episodes, including learning cost;
- final-quarter errors for every fixed power;
- `sweep_then_greedy - meta_epsilon` as a descriptive strong-simple-control comparison;
- oracle fixed and per-episode gaps;
- exploration counts and semantic selections by regime;
- reward/error alignment diagnostics;
- numerical/runtime provenance;
- failures, fallbacks, degenerate validation scales, and exact replay mismatches.

Labels such as `NO_ADAPTATION_VALUE`, `FIXED_POLICY_DOMINATES`, `LEARNING_COST_DOMINATES`, `REGIME_DEPENDENT`, or `REWARD_ENDPOINT_MISMATCH` may be applied descriptively, but labels do not alter the primary decision.

## 14. Exact stream separation

All randomness derives from the private root and exact stream material documented in implementation metadata. At minimum, independent streams are required for:

- global regime schedule;
- model-family order;
- coefficients;
- misspecified-regime coefficient use where applicable;
- initial design;
- candidate pools;
- query noise;
- noiseless validation inputs;
- feedback inputs;
- feedback noise;
- label permutations;
- uniform controller choices;
- epsilon exploration choices.

Changing any one stream must change only its intended role. Development tests must verify independence, deterministic replay, no use of unchosen rewards, no use of noiseless errors in controller trajectories, and correct memory reset across programs.

## 15. Evidence and replay requirements

Evidence is immutable append-only compressed JSONL. It must include enough information for exact regeneration without exposing the private validation root:

- protocol/version/hash metadata;
- stream commitments;
- environment/regime schedule commitment;
- per-episode counterfactual metrics, rewards, coordinate/outcome digests;
- per-controller chosen label, semantic policy, reward, noiseless error, and exploration status;
- runtime environment and cryptographic digests.

Official replay must regenerate evidence from the private root and require exact equality of decision-relevant analysis values. Any mismatch makes validation INVALID rather than PASS/FAIL/INCONCLUSIVE.

Artifacts must be published atomically without overwrite. Private roots must never be committed, printed, embedded in evidence, or stored inside the repository.

## 16. Numerical reproducibility

Development, validation, and replay entrypoints must set `OPENBLAS_CORETYPE=Nehalem` and `OPENBLAS_NUM_THREADS=1` before importing NumPy. Metadata must record active OpenBLAS architecture, thread count, backend count, threadpoolctl version, Python version, NumPy version, platform, and git revision. Active-backend validation is mandatory.

## 17. Resource envelope and power rationale

The validation design contains `128*192*4 = 98,304` counterfactual policy episodes. Development contains `16*192*4 = 12,288`. The wall cap is three hours for validation generation and three hours for replay. The compressed evidence cap is 100 MiB.

Development feasibility pilots with reused episodes indicated that a 96-episode horizon was too short for raw noisy scalar feedback, while 192 episodes showed nonzero headroom under a 1024-point feedback channel. A second design iteration showed that raw noisy NRMSE contained a large predictable noise floor; the noise-adjusted reward in this preregistration was therefore specified before any validation root existed. Those pilots are optimistic because episodes were reused across simulated programs and because development programs are few; they justify feasibility, not effect-size certainty. The chosen 128-program stratified design prioritizes independent program units. If the interval is wide, the result is INCONCLUSIVE rather than justification for top-up.

## 18. Scientific interpretation boundaries

- PASS means scalar-feedback cross-episode empirical-mean control can exploit persistent latent research regimes better than both uniform selection and the strong fixed exact-posterior policy in this frozen mixture.
- PASS does not mean the controller understands regimes, discovers them symbolically, transfers knowledge across programs, or is preferable to a contextual controller.
- FAIL means this controller/feedback/horizon/environment combination did not show adaptation value; it does not prove cross-episode learning impossible.
- INCONCLUSIVE means uncertainty remains too large for the frozen practical margin; it is not evidence of no effect.
