# FMRB-1 Post-Validation Noise and Power Diagnosis

Date: 2026-12-21  
Status: post-hoc diagnostic analysis of the already-archived official validation. This document does not alter the frozen FMRB-1 decision, benchmark, root, or evidence.

## Diagnostic question

Was the official INCONCLUSIVE result primarily evidence of no learnable transfer signal, or was the benchmark too noisy/underpowered to detect the signal that exists?

## Main findings

### 1. Monthly episode rewards are weakly persistent

The mean within-asset/action lag-1 reward correlation was only **0.067** (median 0.053; 10-90% range approximately -0.202 to 0.347). The noncausal winning action repeated in the next month at **22.1%**, above the uniform baseline of 16.7% but still low.

This means within-program persistence exists but is weak. It is not enough, by itself, to explain strong adaptive performance.

### 2. Oracle headroom is largely a winner's-curse mirage

For the action that won episode \(m\), mean reward in that same episode was **0.1263**. In the next episode, that same action's mean fell to **0.0529**, below next-month `simple_rev18` at **0.0596**. It beat `simple_rev18` in only **34.2%** of adjacent transitions.

Therefore the episode oracle mean of 0.1258 is not attainable causal headroom. Much of it is noise selection, not stable action structure that a researcher could have learned in advance.

### 3. Sub-month reward reliability is extremely low

Interleaved odd/even split-half reward correlations were near zero across actions: pooled split-half correlation **-0.0047**. Mean absolute odd/even split differences were about **0.13** rank-IC units, much larger than the preregistered practical margin of 0.005.

This does not prove all variation is measurement noise: predictive structure may genuinely invert at sub-month frequency. Either interpretation is scientifically important. Monthly episode outcomes are dominated by measurement noise and/or fast instability, so episode-specific winners contain very little reliable signal.

### 4. The design had limited power for the preregistered margin

The paired episode-difference standard deviations were about **0.060-0.073**. Even under an optimistic independent-episode approximation, detecting a 0.005 effect with enough precision would require roughly **2,200-3,200 episodes**, before accounting for dependence. FMRB-1 had 1,050 episodes.

The observed conservative interval half-widths imply the benchmark was mainly capable of detecting effects around **0.010 or larger**, not marginal effects close to 0.005. Thus INCONCLUSIVE is partly a power result.

A second frozen-rule limitation is now clear: FAIL required the upper confidence bound below zero. Small positive but practically useless effects cannot be ruled out under that rule. A future benchmark should include a practical-futility decision such as upper bound below the margin, without changing FMRB-1 retroactively.

### 5. Some causal predictive signal existed, but semantic context was weak

Post-hoc causal score diagnostics showed:

- transfer without asset residuals: action-demeaned score/reward correlation **0.080**;
- placebo without asset residuals: **0.040**;
- transfer with asset residuals: **0.150**;
- placebo with asset residuals: **0.144**.

Interpretation: most predictive validity came from asset-specific residual/local adaptation, not semantic context. Semantic context added some signal for `marketrel_ridge` but was inconsistent elsewhere. This explains why C4 was slightly negative even though the causal scores were not pure noise.

### 6. Nonstationarity is material

`simple_rev18` mean reward rose from **0.0511** in 2024 to **0.0707** in 2025, then fell to **0.0548** in 2026. `meanrev_ridge` moved in the opposite direction in 2026. The action ranking is regime dependent, so static cross-program structure alone is not enough; but monthly feedback is too noisy/unstable for the current adaptive mechanism to exploit reliably.

## Scientific conclusion

The most defensible interpretation is **not** simply "transfer does not work." It is:

> FMRB-1's monthly financial experiment rewards have low reliability and weak persistence. The current transfer mechanism extracted only weak semantic-context signal and mostly reused asset-local adaptation. The benchmark was also underpowered for its own practical margin. Consequently the official INCONCLUSIVE outcome is both a negative point-estimate result for the current mechanism and a measurement/design warning for the next benchmark.

The oracle headroom reported in FMRB-1 must not be interpreted as achievable causal headroom. A better causal oracle would need noise-adjusted latent performance, not realized noisy winners.

## Consequences for the next benchmark

Any next phase should satisfy these constraints before implementation:

1. Use newly blinded validation programs; the 35 FMRB-1 validation assets have now been outcome-inspected and may only become development/memory assets.
2. Increase effective sample size and/or reward reliability rather than merely adding controller complexity.
3. Include a practical-futility rule based on the margin, not only evidence of harm relative to zero.
4. Separate mean action-value learning, asset-local adaptation, semantic-context transfer, and noise-selection artifacts.
5. Report noise-adjusted or persistence-aware oracle diagnostics; realized episode-winner oracle is not a realistic upper bound.
6. Prefer hierarchical/uncertainty-aware research policies only if the benchmark can falsify them against strong fixed, local, static, placebo, and no-transfer controls.
7. Do not tune action menus, margins, or cohorts iteratively on validation outcomes. Post-hoc diagnosis may motivate a new preregistered benchmark, but not silent alteration of FMRB-1.

## Immediate recommended direction

A power-aware FMRB-2 should first audit whether a sufficiently large cohort of additional unseen crypto assets can satisfy deterministic data-quality rules over a longer validation window. The FMRB-1 validation assets can then be demoted to development memory, preserving a genuinely blind holdout while testing whether cross-program transfer scales with more evidence. If sufficient unseen coverage does not exist, the alternative is a noise-calibrated financial-research simulator using development-data covariance/nonstationarity, with latent-oracle diagnostics rather than noisy realized-winner oracles.
