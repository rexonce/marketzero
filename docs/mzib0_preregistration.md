# MZIB-0 preregistration — hidden-law active scientific discovery

Frozen before benchmark implementation and before any seed-swept result is run.

## Purpose

Test whether an active scientific agent designs experiments that recover an unknown data-generating law better than equally constrained passive baselines. This is an intelligence test, not a market-alpha claim and not a trading signal.

## Scientific question

Under the same query budget, observation noise, feature bounds, estimator class, and evaluation distribution, does adaptive experiment selection outperform:

1. uniform random probing, and
2. fixed diversity/space-filling probing,

on post-lock prediction of fresh outcomes and sample-efficient law recovery, while preserving false-discovery resistance in null worlds?

## Benchmark worlds

Each world has four continuous observable inputs in `[-1, 1]` and one scalar outcome. The hidden coefficients and noise scale are generated from the experiment seed. The agent never receives the law, coefficients, noise scale, or family label.

World families:

- `additive_sparse`: sparse linear combination of linear, squared, sine, and pairwise-interaction basis terms.
- `interaction_only`: only pairwise interaction terms receive nonzero coefficients.
- `regime_switch`: one coefficient changes sign when a hidden input crosses zero.
- `null`: outcome is independent noise with no causal relation to inputs.

The fixed basis library available to every agent contains intercept, linear, squared, sine, positive-part indicator, pairwise interaction terms, and positive-indicator interaction terms `I[x_i > 0] * x_j` for ordered coordinate pairs. The benchmark measures experiment design, not whether one agent has a superior final estimator. This basis clarification was frozen before implementation and before any benchmark result was run.

## Agents

- `random_uniform`: chooses independent uniform input vectors.
- `fixed_diversity`: chooses a deterministic low-discrepancy/maximin sequence generated before observations; it cannot adapt to outcomes.
- `active_evidence`: starts from a small uniform design, then chooses candidate points with high ridge posterior predictive uncertainty plus bootstrap committee disagreement. It uses the same final ridge estimator and basis library as the baselines.

All agents receive exactly 48 queries unless otherwise stated. A query returns the input vector and noisy scalar outcome only. There is no hidden-state access.

## Prelocked primary metrics

1. **Post-lock normalized RMSE**: after the final hypothesis is frozen, a fresh seed-disjoint validation sample is generated. Score is `1 - RMSE_model / RMSE_mean_baseline`, clipped only for reporting, never for model selection.
2. **Sample efficiency**: the first query count at which rolling post-hoc audit RMSE reaches the preregistered target normalized RMSE of 0.55; agents that never reach it are coded as budget+1. This audit is only for scoring after the experiment and is not visible during selection.
3. **False-discovery resistance**: in null worlds, fraction of runs where the agent claims a law with confidence at least 0.60.
4. **Abstention calibration**: among non-null worlds, fraction of claimed laws with post-lock normalized RMSE better than 0.55; among null worlds, claimed laws should be rare and low confidence.
5. **Active-vs-baseline win rate**: paired per-seed comparison of post-lock normalized RMSE for `active_evidence` against each passive baseline in non-null worlds.

## Validation target

Final validation outcomes include fresh observation noise, because the scientific object being scored is prediction of future observations rather than noiseless curve fitting. The target normalized RMSE of 0.55 is therefore a nontrivial but attainable target only when signal variance materially exceeds noise variance.

## Acceptance criteria

MZIB-0 is considered a positive result only if all of the following hold across at least 24 seeds:

- active beats random on mean post-lock normalized RMSE in non-null worlds;
- active beats fixed diversity on mean post-lock normalized RMSE in non-null worlds;
- active reaches the target in fewer median queries than both baselines or ties within one query;
- active's null-world false-claim rate is no more than 10 percentage points above either passive baseline;
- results are reported without deleting failed seeds or families.

Failure of any criterion is a negative result and must be reported as such. A positive result is evidence only for this synthetic benchmark, not for market alpha or superintelligence.

## Controls and honesty constraints

- No ex-post metric selection. These metrics are frozen before implementation.
- No seed deletion. Runtime or numerical failures count as failures and are reported.
- Hidden-law parameters are inaccessible to agents.
- All agents use the same final estimator and query budget.
- Null worlds are mandatory.
- Final validation is generated only after model lock.
- Code and results must distinguish mechanism reconstruction, missing-past reconstruction, and unknown-future forecasting when applied to funding data.
- This benchmark cannot validate market profitability.
