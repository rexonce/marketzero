# MZIB-5 cross-program research-policy transfer preregistration

Status: frozen before implementation validation, before generation of any private validation root, and before access to any validation outcome.

Protocol version: `MZIB5-XPT-SCIENCE-v1.0`

## 1. Scientific question

Does frozen experience accumulated across completed public research programs improve early research-policy selection in new programs, beyond what a memory-reset controller can learn within each program?

This is a level-3 cross-program research-policy-transfer question. It is distinct from MZIB-4, which tested only within-program cross-episode adaptation. It is not a market-alpha, trading, question-discovery, or general-intelligence claim.

The decision to pursue this question was documented while the MZIB-4 validation was still blind. The exact controller and power analysis below use only public MZIB-4 development evidence and a separate public pilot root. No MZIB-4 validation outcome is used to tune hidden MZIB-5 benchmark parameters.

## 2. What this benchmark does not claim

Even a PASS establishes only narrow cross-program transfer in this synthetic finite-model distribution. It does not establish:

- discovery of previously unspecified scientific questions;
- contextual scientific reasoning in general;
- robustness under real market nonstationarity, costs, execution, or data contamination;
- amortized lifetime efficiency once all training costs are included;
- financial alpha, paper-trading readiness, or superintelligence.

## 3. Research-only use constraint

All code, data, and evidence are research-only. No trading or live execution is authorized. Validation outcomes must not be used to tune the benchmark, controller, acquisition strengths, horizons, endpoints, or decision rules. A distinct future benchmark may use validation results as scientific evidence, but no top-up validation of this hypothesis is permitted.

## 4. Continuity with MZIB-4

The low-level research worlds deliberately remain the MZIB-4 worlds. The MZIB-4 preregistration incorporated by reference for these low-level definitions has SHA256 `20cfdb479dc6f88952b29d621a82512fe45971982a4800ea7f0033aee998871a`:

- four-dimensional uniform inputs on `[-1,1]^4`;
- finite model library `linear`, `interaction`, `hinge`, and `sine` with the MZIB-4 bases;
- coefficient prior `Normal(0,0.8^2)` and the same reference-grid acceptance rule;
- four persistent latent program regimes: `correct_gaussian`, `heavytail_noise`, `misspecified_mean`, and `low_noise_correct`;
- the same heavy-tail transformation, query budget, candidate pools, matched counterfactual policy paths, noiseless validation-error metric, noisy feedback-reward metric, and powers `(0.0,0.5,1.0,2.0)`;
- final inference always uses the exact posterior-weighted finite-model mixture regardless of acquisition power.

This continuity is intentional. MZIB-5 changes the transfer architecture and endpoint, not the underlying environment, so the new benchmark isolates cross-program accumulation rather than moving the environment. No MZIB-4 acceptance criterion or validation artifact is altered.

## 5. Stable semantic actions

MZIB-4 randomly permuted semantic powers onto labels inside each program because no cross-program transfer was being tested. That randomization would make cross-program semantic transfer impossible by construction. In real research, actions such as exact posterior weighting, tempering, sharpening, or outcome-independent geometry have persistent meanings.

MZIB-5 therefore uses stable semantic action identities:

- `p0`: power `0.0`;
- `p05`: power `0.5`;
- `p1`: power `1.0`;
- `p2`: power `2.0`.

Controllers may know these semantic identities. Positional shortcuts are controlled by fixed/uniform controls and by the scrambled-training placebo defined below. The placebo destroys the semantic arm mapping during training while preserving marginal reward-scale information.

## 6. Phases and program counts

There are three independent phases:

1. public training phase: 64 programs, exactly 16 per regime;
2. public development phase: 16 programs, exactly 4 per regime;
3. private validation phase: 128 programs, exactly 32 per regime.

Every program has 192 episodes. Controller memory resets at every program boundary. The program is the independent statistical unit. A single evaluator-generated schedule permutes exactly balanced regime assignments within each phase.

The public training root is exactly `mzib5-xpt-training-root-v1`; the public development root is exactly `mzib5-xpt-development-root-v1`. The validation root is generated only after implementation freeze. It must be exactly 64 lowercase hexadecimal characters, generated outside the repository, kept owner-only with no group/other permissions, never printed or committed, and represented only by the SHA256 of those exact characters without a trailing newline.

## 7. Episode structure

Each episode is exactly the MZIB-4 low-level episode:

1. query budget 48;
2. first four coordinates form a fixed shared initial design;
3. remaining queries are selected independently within each policy path from matched 48-candidate pools;
4. all counterfactual policy paths in the same episode use the same initial design, validation inputs, feedback inputs, candidate pools, query noise, feedback noise, true coefficients, and regime;
5. only selected coordinates and resulting noisy outcomes may differ across policy paths.

The four counterfactual acquisition powers are the MZIB-4 powers. Noiseless error and scalar noisy reward are exactly as defined in MZIB-4, including the noise-adjusted reward

```text
noise_var = sigma^2
total_variance = mean((y_feedback - mean(y_feedback))^2)
adjusted_mse = mean((prediction - y_feedback)^2) - noise_var
reward = -adjusted_mse / total_variance
```

`total_variance` must be finite and exceed `1e-10`; otherwise the episode is invalid rather than silently clamped.

## 8. Training interaction and information boundary

The training phase is a completed public research phase. Training interaction uses a program-specific random permutation of exactly 48 occurrences of each semantic arm across the 192 episodes. Thus every training program has exactly 48 chosen-reward observations for every arm.

Only the reward of the chosen arm may enter transfer-parameter fitting. The fitting procedure must not use:

- unchosen-arm rewards;
- noiseless validation errors;
- hidden regime labels;
- true model identities;
- coefficients or root material;
- validation-phase outcomes;
- future validation-program rewards.

Training evidence must explicitly record the chosen arm and chosen reward for every training episode. Unchosen counterfactual rows may exist in the simulator evidence for auditing, but development tests must prove that perturbing them does not alter fitted transfer parameters.

Validation controllers may use only frozen training-phase parameters plus rewards for arms they actually chose earlier in the current validation program.

## 9. Latent-mixture transfer controller

Let arms be indexed `a in {0,1,2,3}` corresponding semantically to `(p0,p05,p1,p2)`. For training program `i` and arm `a`, let `u_ia` be the mean of its exactly 48 chosen rewards and `v_ia` their unbiased sample variance. Let `z_i = mean_a u_ia` and `N=64`.

Fit a four-component one-dimensional deterministic centroid clustering to `{z_i}` by the following procedure:

1. sort the `z_i` increasingly;
2. for `k=0,1,2,3`, initialize centroid `c_k` at the order statistic with zero-based index `min(N-1, floor((k+0.5)*N/4))`;
3. run exactly 100 Lloyd k-means assignment/update iterations under the frozen double-precision implementation, with lowest-index tie-breaking in every assignment;
4. recompute assignments once after the final centroid update;
5. if any component has zero assigned programs, any centroid is nonfinite, or any fitted variance is not positive, the training fit is invalid rather than silently repaired.

Let `A_ik` be the resulting hard assignment indicator and `n_k` the number of training programs assigned to component `k`. Compute:

```text
pi_k  = n_k / N
mu_ka = mean(u_ia | A_ik=1)
within_ka = mean(v_ia | A_ik=1)
between_ka = unbiased_sample_variance(u_ia | A_ik=1) if n_k > 1, otherwise within_ka
s2_ka = within_ka + between_ka
```

This is deliberately a simple deterministic latent-centroid controller rather than a neural meta-learner or an unstable unconstrained Gaussian-mixture EM. The public pilot showed that unconstrained EM could merge the correct-Gaussian and low-noise reward-scale clusters despite clear separation; centroid clustering remained stable. All quantities use the exact floating-point implementation in the frozen module. The fitted parameters `(pi,mu,s2)` are the only cross-program information passed to deployment.

In a validation program, initialize `log q_k=log(pi_k)`. At each episode:

1. compute posterior expected reward `M_a = sum_k q_k mu_ka` after normalizing `q`;
2. choose `a_t = argmax_a M_a`, breaking ties by lowest arm index;
3. observe only the chosen scalar reward `r_t`;
4. update each component by Gaussian likelihood:

```text
log q_k <- log q_k - 0.5 * [log(2π*s2_ka_t) + (r_t - mu_ka_t)^2 / s2_ka_t]
```

5. normalize `q` numerically before the next episode.

There is no forced sweep and no epsilon exploration in the transfer controller. This is deliberate: the test is whether frozen cross-program structure provides useful prior information. Within-program learners and uniform selection provide the exploration controls.

## 10. Scrambled-training placebo

The placebo uses exactly the same training-fitting and validation-deployment procedure, except that before fitting, semantic arm labels are permuted independently within every training program by an evaluator-generated permutation stream. Validation arm identities remain fixed.

This preserves reward-scale and clustering structure but destroys coherent cross-program semantic arm mapping. If the real transfer controller does not outperform this placebo, any apparent benefit cannot be attributed to learned semantic research-policy transfer.

## 11. Controllers

Deployable or control controllers:

- `fixed_p0`, `fixed_p05`, `fixed_p1`, `fixed_p2`;
- `uniform_random`: independent evaluator-generated uniform semantic-arm choices in every episode;
- `within_epsilon`: memory-reset MZIB-4-style empirical-mean controller; forced sweep of `p0,p05,p1,p2` in the first four episodes, then epsilon `0.10` exploration using evaluator-generated slots and lowest-index tie-breaking;
- `sweep_then_greedy`: identical forced sweep but no epsilon exploration;
- `latent_mixture_transfer`: the controller in section 9;
- `placebo_mixture_transfer`: the scrambled-training placebo in section 10.

Non-deployable diagnostics:

- `oracle_best_fixed`: hindsight fixed semantic power with minimum mean noiseless validation error across all 192 episodes within that program;
- `oracle_per_episode`: hindsight best power in each episode.

## 12. Primary estimand

The primary endpoint is mean noiseless validation error over episodes 0–47 inclusive, the first quarter. This endpoint targets early adaptation cost, where cross-program transfer should matter. It was selected before any MZIB-5 validation root existed and is symmetric in length with the MZIB-4 final-quarter window.

The unit of analysis is the program mean. Primary contrasts, positive favoring `latent_mixture_transfer`, are:

1. transfer value: `within_epsilon_error - latent_mixture_transfer_error`;
2. practical value: `fixed_p1_error - latent_mixture_transfer_error`;
3. semantic-transfer mechanism: `placebo_mixture_transfer_error - latent_mixture_transfer_error`.

The minimum meaningful effect is `delta=0.005` noiseless normalized-RMSE units.

## 13. Bootstrap and decision rules

Use 20,000 stratified bootstrap draws over programs, with strata equal to the four regimes and seed `2026122405`. Bootstrap intervals are percentile 95% intervals.

For each primary contrast:

- contrast PASS: lower interval bound strictly exceeds `delta`;
- contrast FAIL: upper interval bound is strictly below `0`;
- otherwise INCONCLUSIVE.

Overall decision:

- PASS only if all three primary contrasts PASS;
- FAIL if any primary contrast FAILS;
- otherwise INCONCLUSIVE.

No top-up, threshold revision, regime reweighting, selective endpoint, or post-hoc controller change is permitted.

## 14. Pilot evidence and power rationale

Before this freeze, an open public pilot generated 64 programs (16 per regime) under root `mzib5-open-pilot-root-v1`, independent of any future validation root. The pilot was generated with the already-frozen MZIB-4 low-level implementation and a custom public phase identifier; its numerical streams are therefore independent of the MZIB5 implementation streams, but the generative family is the same. It is distribution/power evidence only, not an exact rehearsal artifact. The pilot evidence SHA256 is:

`62241581a8269f38becb90bb7034cb1724ce5f55a89de29e7b35bcef03c64ab0`

The balanced-training centroid pilot analysis output SHA256 is `bec2389ad2a8e2706e56287e695721940d50a8569e2b61d7e2fd101c39b0e0fc`. The pilot is feasibility evidence only and is not a validation artifact.

The pilot used only public development-scale data. With 12 training programs per regime and 4 heldout programs per regime, first-quarter mean contrasts under the frozen balanced-training and centroid-clustering procedure were approximately:

- within-epsilon minus transfer: `0.0184`;
- fixed p1 minus transfer: `0.0152`;
- scrambled placebo minus transfer: `0.0260`.

Pilot cluster recovery required sufficient training programs and a stable clustering rule: unconstrained Gaussian-mixture EM sometimes merged the correct-Gaussian and low-noise reward-scale clusters, while the frozen deterministic centroid procedure recovered four stable clusters with 12 training programs per regime. This motivates 64 training programs (16 per regime) rather than a smaller training phase.

A rough variance scaling from 16 to 128 validation programs suggests that if pilot means and program variances transport, all three primary contrasts can have adequate power. This is only a feasibility projection, not a validation outcome. Pilot deviations were regime-dependent, especially early misclassification cost in correct-Gaussian programs. INCONCLUSIVE remains a scientifically plausible result.

## 15. Required secondary reporting

The analysis must report, without selective omission:

- per-regime controller errors and primary contrasts;
- first-quarter, final-quarter, and all-episode cumulative errors;
- uniform-random and sweep-then-greedy contrasts relative to transfer;
- oracle fixed and per-episode gaps;
- component posterior paths, final component weights, exploration/action selections, and tie counts by regime;
- reward/error alignment diagnostics;
- training-phase uniform exploration cost and a non-primary amortization diagnostic;
- numerical/runtime provenance;
- coefficient fallbacks, degenerate validation scales, invalid training-fit events, exact replay mismatches, and evidence that any apparent transfer is not merely unexplained reward-scale positioning;
- the distinction between validation-phase transfer benefit and lifetime cost including training.

Labels such as `NO_TRANSFER_VALUE`, `FIXED_POLICY_DOMINATES`, `PLACEBO_NOT_SEPARATED`, `REGIME_DEPENDENT`, `TRAINING_COST_DOMINATES`, or `EARLY_ONLY_EFFECT` may be applied descriptively, but labels do not alter the primary decision.

## 16. Exact stream separation

All randomness derives from phase-specific roots and exact stream material documented in implementation metadata. Episode stream material must use template `mzib5-xpt-stream-v1|{root}|{phase_id}|{program}|{episode}|{stream_id}|{index}` and global stream material `mzib5-xpt-global-v1|{root}|{phase_id}|{stream}`. Phase ids are training `1`, development `2`, validation `3`. At minimum, independent streams are required for:

- global regime schedules;
- model-family order;
- coefficients;
- initial designs;
- candidate pools;
- query noise;
- noiseless validation inputs;
- feedback inputs;
- feedback noise;
- balanced training-arm order;
- uniform validation-controller choices;
- epsilon exploration choices;
- placebo arm permutations.

Changing any one stream must change only its intended role. Development tests must verify independence, deterministic replay, no use of unchosen rewards in fitting or deployment, no use of noiseless errors in controller trajectories, correct memory reset across programs, and correct separation of training/development/validation roots.

## 17. Evidence and replay requirements

Evidence is immutable append-only compressed JSONL. It must include enough information for exact regeneration without exposing the private validation root:

- protocol version and preregistration hash;
- phase, program/episode counts, regime schedule commitment, stream commitments, numerical backend, and module hash;
- chosen training interactions and frozen transfer-parameter hash;
- every counterfactual episode policy reward/error needed for auditing;
- every controller step, selected semantic arm, observed chosen reward, and resulting noiseless evaluator error;
- no private root or unhashed secret material.

Replay must regenerate all episodes and controller rows exactly from the root, phase, public parameters, and evidence. Exact replay means zero numerical mismatches. The validation runner must reject any evidence that does not replay exactly.

## 18. Development/validation separation and resource caps

Development and training evidence may be inspected for implementation integrity, controller fitting, feasibility, and power analysis. Validation evidence may be generated exactly once after implementation freeze and root commitment. No validation outcome may be inspected before the official analysis artifact is complete.

Compressed validation evidence plus analysis sidecars must remain below 100 MiB. Official validation wall time must remain below three hours on the pinned execution environment. Numerical execution must pin one OpenBLAS thread and `OPENBLAS_CORETYPE=Nehalem`; backend and software versions must be recorded in implementation metadata. Training and development generation must use the same numerical pinning.

## 19. Historical interpretive constraint

Within each program only the latent regime is persistent; model families and coefficients are redrawn across episodes according to the frozen MZIB-4 rules. The benchmark therefore tests transfer of regime-level research-policy structure, not transfer of fixed coefficient values. This benchmark is a test of cross-program transfer under stable semantic actions in one synthetic environment family. It is not a referendum on all forms of meta-learning. A PASS does not imply richer feedback, real markets, or question discovery will work. A FAIL or INCONCLUSIVE result does not prove cross-program research learning is impossible in general. Scientific truth is more important than defending this design or making transfer win.
