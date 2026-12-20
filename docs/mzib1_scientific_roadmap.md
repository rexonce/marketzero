# MZIB-1 scientific roadmap

**Status:** research program roadmap. Research-only synthetic benchmarking; no market-alpha, trading, profitability, or superintelligence claim.

## What MZIB-0.2 established

The official MZIB-0.2 validation falsified the current Hybrid committee acquisition rule in correctly specified homoskedastic hidden-law worlds. Geometry-only design was best, Hybrid and Ghost were nearly tied and worse, and Fixed Diversity was worst. Hybrid and Ghost produced substantially different adaptive paths but almost identical final performance. The main problem was therefore the adaptive committee machinery itself, not target-outcome coupling specifically.

This does not falsify adaptive science generally. It shows that the current mechanism fails in an environment where outcomes carry little additional design information beyond geometry.

## Pre-freeze feasibility screening

Before freezing a follow-on benchmark, two inexpensive feasibility screens were run outside the validation stream. They are not evidence, not validation outcomes, and were not used to alter any completed result.

1. **Heteroskedastic noise-aware screening.** A simple `posterior-variance / noise` oracle selector did not beat geometry under the historical unweighted final estimator; it often performed worse. Oracle-weighted estimation improved performance more than noise-aware query selection. This suggests that naive heteroskedastic noise weighting primarily tests estimation quality, not experiment selection, and can sacrifice too much geometric coverage.
2. **Localized-misspecification screening.** The previous Hybrid committee selector also did not improve over geometry in an informal localized-bump screen. This does not falsify misspecification adaptation, but it means the old committee rule should not be presumed salvageable.
3. **Cross-episode replay screening.** Using official MZIB-0.2 counterfactual episode outcomes as a planning-only replay, a simple stationary ε-greedy research controller did not learn instantly: ordinary UCB was weak, but ε-greedy showed a clear final-quarter improvement over uniform after long horizons. This is exactly the kind of nontrivial cross-episode credit-assignment problem the long-term mission requires.

These screens motivate shifting MZIB-1 away from another within-episode acquisition variant and toward the central untested capability: learning from accumulated research experience.

## MZIB-1 decision

The next frozen experiment is **cross-episode research-policy learning**.

Question: can a controller use only the outcomes of experiments it actually selected in previous episodes to become better at selecting experiment-selection policies in later episodes?

This is distinct from MZIB-0.2:

- MZIB-0.2: within-episode query selection; all agents reset each episode.
- MZIB-1: across-episode research-policy selection; the controller carries memory between episodes.

The policy menu initially consists of frozen MZIB-0.2 deployable experimenters: Fixed Diversity, Geometry-Only, and Hybrid Original. Ghost Replay is excluded because donor outcomes are evaluator controls, not deployable data. The controller comparison includes outcome-blind uniform/fixed controls, a strong `sweep_then_greedy` minimal-learning ablation, ε-greedy cross-episode learning, and a non-deployable oracle ceiling.

## Interpretation boundaries

Even a positive MZIB-1 result would establish only a narrow form of cross-episode bandit-style policy learning in synthetic hidden-law worlds. It would not establish open-ended scientific-question discovery, financial alpha, trading readiness, or superintelligence.

A negative result would not prove that cross-episode research learning is impossible. It would show that this controller, feedback channel, horizon, and environment did not meet the frozen practical target.

## Later stages

After MZIB-1, the next research question should depend on the result:

- If learning succeeds narrowly, test richer contextual/nonstationary research environments rather than merely scaling the same bandit.
- If learning fails or remains inconclusive, diagnose whether the bottleneck is reward noise, horizon, controller class, or insufficient performance separation between policies.
- Heteroskedastic and misspecified within-episode feedback remain open research directions, but they require better principled acquisition mechanisms than the rejected MZIB-0.2 committee or the naive noise-ratio rule.
