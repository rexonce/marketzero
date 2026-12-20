# MZIB-1 preregistration: cross-episode research-policy learning

**Version:** `MZIB1-CRPL-SCIENCE-v1.0`  
**Status:** controlled scientific preregistration before implementation validation. Research-only synthetic benchmark. No market alpha, trading readiness, profitability, or superintelligence claim.

## 1. Scientific objective

Test whether a research controller can use accumulated outcomes from experiments it actually selected in earlier episodes to select better experiment-selection policies in later episodes.

This is a narrow test of cross-episode research-policy learning. It does not test open-ended question discovery, financial performance, or learned improvement of the underlying low-level acquisition algorithms.

### 1.1 Research positioning

MZIB-1 is deliberately framed as a stationary, noncontextual stochastic bandit over research policies. This follows the terminology and caution of the multi-armed-bandit literature, especially Lattimore and Szepesvári's *Bandit Algorithms* and Bubeck and Cesa-Bianchi's regret-analysis framework: outcome feedback may update only the arms actually chosen, while evaluator counterfactuals are used solely for analysis. The low-level hidden-law episodes remain Bayesian experimental-design problems in the sense discussed by Rainforth et al. (*Modern Bayesian Experimental Design*, 2024) and deep adaptive design work such as Foster et al. (2021), but MZIB-1 does not claim to improve those low-level design algorithms. It isolates the higher-level credit-assignment question of whether experience across episodes improves policy selection.

This benchmark is intentionally noncontextual: the controller does not receive the mean-family identity or episode features before selection. Success therefore establishes only minimal cross-episode policy learning under a stationary menu, not contextual research allocation, nonstationary adaptation, or open-ended scientific agency.

## 2. Relationship to MZIB-0.2

MZIB-0.2 established that, in the historical homoskedastic hidden-law distribution, frozen deployable low-level policies have different performance: Geometry-Only was best, Hybrid Original intermediate, and Fixed Diversity worst. MZIB-1 does not alter or revalidate that result. It uses those frozen policies as a menu and asks whether a controller can learn which menu item works from experience.

The labels of the menu items are randomly permuted within every research program. The learning controller sees only labels and the rewards of labels it actually selects. It does not receive semantic identities. This prevents it from exploiting prior knowledge of which label is Geometry.

## 3. Low-level experiment menu

Exactly three semantic low-level policies are available:

1. `fixed_diversity`
2. `geometry_only`
3. `hybrid_original`

Their mathematical definitions, query budget, warm prefix, candidate count, committee size, basis library, ridge estimator, validation count, validation-noise handling, and hidden-law world generators are exactly the MZIB-0.2 frozen definitions. No Ghost/donor policy is deployable in MZIB-1.

Query budget per episode: 48. Warm prefix: 12. Candidate count: 256. Committee size: 5. Validation count: 512.

## 4. Research programs and episodes

A research program is a sequence of 96 episodes.

Each program contains 32 consecutive triplets. Each triplet contains exactly one episode from each non-null mean family:

- `additive_sparse`
- `interaction_only`
- `regime_switch`

The order of the three families within each triplet is independently randomized by evaluator-controlled streams. Null episodes are not part of the confirmatory design; null safety was separately tested in MZIB-0.2 and is not revalidated here.

Validation uses 64 independent programs. Development uses 6 disjoint programs. A program is the independence/bootstrap unit.

Episodes within a program are sequentially experienced by learning controllers, but all counterfactual low-level policy outcomes are computed by the evaluator for paired analysis. Because `oracle_best_fixed` is data-dependent and validation-only, development replay may use a fixed dummy semantic policy merely to exercise controller plumbing; that dummy is not an oracle estimate and no development efficacy analysis is permitted.

## 5. Policy-label permutation

For every program, one uniform random permutation of the three semantic policies is independently drawn. Labels are `0`, `1`, and `2`. The same permutation applies to every controller evaluated on that program so controller comparisons are paired.

The learning controller sees only the label it chose and the scalar reward for that chosen label. It never sees semantic identities, unchosen rewards, validation inputs, validation rows, stream material, root material, or future rewards.

## 6. Performance feedback channel

At the end of each episode, the controller receives the scalar final noisy normalized RMSE for the selected label. Reward is defined as:

```text
reward = -final_noisy_nrmse
```

Higher reward is better. The controller may update only after the episode is complete. It cannot use this scalar to affect queries inside the same episode.

This feedback models a researcher receiving a held-out evaluation result after completing an experiment. It does not reveal validation inputs, validation rows, noise realizations, coefficients, or unchosen counterfactual performance.

## 7. Controllers

Exactly five evaluated controllers:

1. `uniform_random`: chooses uniformly among labels every episode and never uses outcomes.
2. `fixed_label0`: chooses label `0` every episode and never uses outcomes.
3. `meta_epsilon`: ε-greedy empirical-mean controller with fixed ε = 0.10.
4. `sweep_then_greedy`: strong simple learning ablation that performs the same initial three-label sweep and then always exploits the current empirical-mean label without random exploration.
5. `oracle_best_fixed`: non-deployable ceiling that always selects the semantic policy with the smallest mean final noisy normalized RMSE across all validation target episodes. Ties are broken by the semantic order in section 3. Mean computation is deterministic: values for each semantic policy are sorted in descending order, summed with `math.fsum`, and divided by their count. This controller is descriptive only and cannot be a research recommendation.

### 7.1 `meta_epsilon` exact rule

For each program independently:

- initialize count and empirical reward sum at zero for every label;
- episodes 0, 1 and 2 force labels 0, 1 and 2 respectively;
- on each later episode, draw exactly one evaluator-controlled uniform random number `u` and exactly one uniform random label `r`, regardless of whether exploration occurs, so stream draw counts never depend on controller state;
- if `u < 0.10`, choose `r`;
- otherwise choose the lowest-numbered label among labels with maximal empirical mean reward;
- observe only the chosen label's reward and update that label's count and sum;
- carry no memory across programs.

The value ε = 0.10 is frozen before MZIB-1 implementation and validation. It was informed only by planning-only counterfactual replay of the already-completed MZIB-0.2 official results and by the need for continuing exploration in a stationary menu; it was not selected using any MZIB-1 development or validation outcome, because none exists yet.

The same frozen exploration random streams are used for every controller comparison that requires them. Exploration randomness is independent of outcomes and semantic identities.

### 7.2 `sweep_then_greedy` exact rule

For each program independently:

- initialize count and empirical reward sum at zero for every label;
- episodes 0, 1 and 2 force labels 0, 1 and 2 respectively;
- on each later episode, choose the lowest-numbered label among labels with maximal empirical mean reward;
- never use random exploration after the initial sweep;
- observe only the chosen label's reward and update that label's count and sum;
- carry no memory across programs.

This ablation is important because beating uniform random selection is not, by itself, strong evidence of sophisticated research control. `sweep_then_greedy` therefore provides a stronger minimal-learning comparator. Comparisons involving it are descriptive unless explicitly named confirmatory.

## 8. Evaluator counterfactuals

For every episode, the evaluator computes final outcomes for all three semantic policies under paired streams. Controller actions do not influence low-level query paths. This is synthetic off-policy evaluation: unchosen counterfactuals are evaluator evidence, never controller inputs.

Target query-noise standard-normal draws are shared across semantic policies by query index within an episode. Candidate pools and committee bootstrap indices are evaluator-generated deterministic public-control streams. Validation inputs and validation noise are shared across semantic policies within an episode.

## 9. Primary endpoint and independence unit

The primary per-episode error is final noisy normalized RMSE after 48 queries.

The primary evaluation window is the final quarter of each 96-episode program: episodes 72 through 95 inclusive.

For each controller and program, compute mean final noisy normalized RMSE over those 24 episodes. The program is the independence unit. Bootstrap resampling occurs over programs, never episodes.

## 10. Confirmatory contrast

Define:

```text
D = uniform_random_error - meta_epsilon_error
```

Positive values favor `meta_epsilon`.

- PASS if lower confidence bound `L > 0.005`.
- FAIL against the practical target if upper confidence bound `U < 0.005`.
- Otherwise INCONCLUSIVE, including equality.
- FAIL does not imply zero effect, harm or equivalence.

The margin `0.005` is retained from MZIB-0.2 as the minimum practically meaningful absolute normalized-RMSE improvement.

### 10.1 Planning-only power justification

Before implementation, a planning-only counterfactual replay of the already-completed MZIB-0.2 official signal episodes estimated a final-quarter `uniform_random - meta_epsilon` advantage of approximately `0.0076` normalized-RMSE units with approximate program-level standard deviation `0.0066` at horizon 96. Under a normal approximation with 64 programs, the standard error is approximately `0.00082`, giving roughly 80–90% power to pass the `0.005` lower-bound criterion if that planning effect is real, and high power to reject the practical target when the true advantage is zero. This is not a measured MZIB-1 power result: replay reuses completed episodes, cannot represent all independent world-order variation, and was used only to choose a feasible screening size. The formal PASS/FAIL/INCONCLUSIVE rules above remain exact regardless of this approximation.

## 11. Secondary ceiling analysis

Define oracle-ceiling gap:

```text
GAP = meta_epsilon_error - oracle_best_fixed_error
```

Positive values mean the learning controller remains worse than the non-deployable best-fixed-policy ceiling.

If the primary test passes:

- near-ceiling convergence if the upper confidence bound for `GAP < 0.005`;
- otherwise INCONCLUSIVE.

If the primary test does not pass, report `GAP` descriptively as `NOT_TESTED_CONFIRMATORILY`.

Because `oracle_best_fixed` is data-dependent and non-deployable, beating it is not required. The ceiling analysis measures remaining regret after learning, not superiority to an oracle.

## 12. Descriptive endpoints

Report:

- cumulative regret relative to `oracle_best_fixed` over all 96 episodes;
- mean regret by episode quartile;
- fraction of final-quarter choices that select the oracle-best semantic policy;
- final-quarter error for each semantic fixed policy;
- `fixed_label0` performance;
- final-quarter and cumulative comparisons between `meta_epsilon` and `sweep_then_greedy`, including whether continuing ε-greedy exploration helps or hurts in this stationary menu;
- noiseless normalized RMSE summaries;
- arithmetic means by mean family.

These endpoints are descriptive unless explicitly named confirmatory above.

## 13. Bootstrap analysis

Sort validation programs by committed program index. Use:

```python
rng = np.random.Generator(np.random.PCG64(2026122101))
bootstrap_indices = rng.integers(0, 64, size=(20000, 64), dtype=np.int64)
```

Apply the same matrix to every contrast. Use float64, percentile quantiles `[0.025, 0.975]`, `method="linear"`, and compare unrounded bounds. Report the matrix digest. One final look. No post-result top-up.

## 14. Random streams and information boundaries

Low-level episode streams reuse the exact MZIB-0.2 deterministic stream derivation and mathematical stream IDs, with these MZIB-1 changes only:

- the root is the MZIB-1 development or validation root;
- the global low-level block index is `program_index * 96 + episode_index`;
- only non-null families are used;
- no donor/Ghost streams are required.

Program-level streams use a separate exact manifest:

```text
material = "mzib1-crpl-stream-v1|" + root + "|" + phase_id + "|" + program + "|" + stream_id + "|" + index
seed = little-endian unsigned uint64 formed from first 8 bytes of SHA256(UTF-8(material))
```

Phase IDs: development=1, validation=2.

Program-level stream IDs are decimal integers in the material string:

- `family_order=1`
- `policy_permutation=2`
- `uniform_choices=3`
- `epsilon_exploration=4`

Exact program-level generation rules:

- For triplet index `k`, `family_order` uses `Generator(PCG64(seed)).permutation(3)`; `[0,1,2]` maps to `[additive_sparse, interaction_only, regime_switch]` before permutation.
- For each program, `policy_permutation` uses one `permutation(3)`; the resulting array maps label `0,1,2` to semantic policies in the section-3 order.
- For each episode, `uniform_choices` uses one `integers(0, 3)` draw.
- For each episode after the initial sweep, `epsilon_exploration` uses exactly one `uniform()` draw followed by exactly one `integers(0, 3)` draw.

The public development root is exactly:

```text
mzib1-crpl-development-root-v1
```

The validation root does not exist in this scientific freeze and must not be inferred. Before any validation, an independent executable seal must commit to a private 256-bit validation root by publishing only `SHA256(validation_root_hex)`. No controller or low-level selector may receive the root, stream material or seed-derivation ability.

No stream may depend on process scheduling, wall-clock time, Python object identity, controller state, another controller's draw count, or execution order. Selectors must never receive root material or seed-derivation ability.

## 15. Interaction counts and resource envelopes

Validation low-level target interactions:

```text
64 programs × 96 episodes × 3 semantic policies × 48 queries = 884,736
```

Development low-level target interactions:

```text
6 programs × 96 episodes × 3 semantic policies × 48 queries = 82,944
```

Development hard cap: 30 minutes wall clock. Validation hard cap: 3 hours wall clock. Memory hard cap: 8 GiB across the process tree. Evidence cap: 100 MiB = 104,857,600 bytes gzip compressed including analysis sidecars.

Because MZIB-1 is not a within-episode acquisition-mechanism audit, compact evidence may store episode-level metrics and coordinate/outcome digests rather than every query row for most episodes. Full query paths must remain exactly reproducible from private streams and immutable source. Development integrity fixtures must verify that reproduction.

For auditability, full query-level step records are required for development program 0 and validation programs 0 and 1. These programs are fixed before any validation outcomes exist and are not selected using performance.

## 16. Required evidence

Evidence must include:

- protocol version and exact stream manifest;
- source and environment digests;
- root commitments, never private roots;
- program, episode, family and semantic-policy assignments or commitments;
- policy-label permutation commitments;
- final noisy/noiseless metrics for every semantic policy and episode;
- full query-level step records for the fixed audit subset named above;
- coordinate and outcome digests for every low-level policy path;
- validation digests;
- every controller's chosen label, observed reward, and resulting program-level trajectory;
- program-level family schedules, policy-label permutations, uniform choices, ε-exploration streams, and their commitments;
- integrity record;
- final bootstrap analysis.

Unchosen counterfactual rewards may appear in evaluator evidence but must be absent from controller-input records.

## 17. Required development integrity fixtures

Development-only invariants, not efficacy tests:

1. Controller inputs contain no unchosen rewards.
2. Changing an unchosen reward does not alter the `meta_epsilon` trajectory.
3. Changing a previously observed chosen reward can alter later `meta_epsilon` choices.
4. Semantic policy-label permutation can differ across programs but is identical across controllers within a program.
5. Family triplets contain exactly one of each non-null family.
6. Low-level Fixed and Geometry paths are invariant to controller actions, execution order and other arms.
7. Low-level Hybrid paths are invariant to controller actions, execution order and other arms.
8. Validation inputs/outcomes do not influence within-episode acquisition.
9. Compact evidence digests reproduce the full paths exactly under deterministic replay.
10. Duplicate, missing or malformed evidence is rejected.
11. Controller execution order does not change trajectories.

Tests may not select hyperparameters, margins or methods using development efficacy outcomes.

## 18. Interpretation boundaries

PASS would establish only that fixed ε-greedy empirical-mean research control can learn a better policy-selection distribution than outcome-blind uniform selection from scalar terminal feedback in this stationary, noncontextual synthetic hidden-law distribution. It would not by itself establish superiority to the strong simple `sweep_then_greedy` ablation. It would not establish:

- learned improvement of low-level acquisition algorithms;
- contextual or nonstationary research-policy learning;
- open-ended scientific-question discovery;
- financial alpha, paper-trading readiness, or superintelligence.

FAIL or INCONCLUSIVE would not prove cross-episode learning impossible. It would mean this controller/feedback/horizon/environment combination did not meet the frozen practical target.
