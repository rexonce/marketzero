# MZIB-2 finite-model discrimination: official validation analysis

## Status

Official validation was run exactly once under `MZIB2-FMD-SCIENCE-v1.0` after the implementation freeze and public validation-root commitment. This report is an archive and analysis of that single run. It is not permission to tune or rerun the same benchmark.

- validation-root commitment SHA256: `0fda908d0a68ca101d84f1cfb6cd0f621366d8258f472f61e84633dbc3801e23`
- preregistration SHA256: `e8f5a4209f48f1b96ea327a21cf48f86e8329df2bb5f147c19817d9cbd6f70d6`
- frozen module SHA256: `60e532ebbc2120ea80082f1996f32dab4430f5dea0d6d6fd75419c47a5a747d6`
- evidence SHA256: `927f888cb9c34309259c9b5487962414a56469da3b81ec00cb1cf6bf317093c1`
- analysis SHA256: `c347f706051689c90964a6ccfa70a7e504b0d1011dd7855f241094f385e2ec49`
- replay SHA256: `0d84c79ec57c23020dcd4728ee75bfd75de322626e7d2465ac2b79a80562b3b2`
- exact replay: **true**, zero mismatches
- episodes: 768, balanced across four true model classes and three noise strata
- official decision: **INCONCLUSIVE**

## Frozen primary results

Positive values mean lower normalized validation RMSE for `outcome_discrim`.

| contrast | frozen decision | mean | bootstrap interval | median episode difference | positive episodes |
|---|---:|---:|---:|---:|---:|
| mechanism: `placebo_discrim - outcome_discrim` | PASS | 0.019231846940973327 | [0.00501554824627073, 0.03384958387757622] | 0.00470499977408724 | 412/768 |
| practical: `geometry_v - outcome_discrim` | INCONCLUSIVE | 0.011717148908640939 | [-0.0008139595886901098, 0.024130735293032144] | 0.0 | 382/768 |

The overall frozen decision is therefore **INCONCLUSIVE**: the mechanism contrast passed, but the practical promotion contrast did not pass. This is neither evidence of absence nor evidence of a practically useful adaptive system.

## Arm-level predictive errors

Mean normalized validation RMSE, lower is better:

| arm | mean error |
|---|---:|
| outcome_discrim | 0.24727966251138467 |
| geometry_v | 0.25899681142002556 |
| placebo_discrim | 0.26651150945235796 |
| oracle_model | 0.2677436206634228 |
| random_fixed | 0.3051762766836115 |

The oracle arm is not a strict performance ceiling. It selects inputs using geometry for the hidden true model, but final prediction remains Bayesian model averaging over all models. Its worse mean than `outcome_discrim` is therefore not a paradox and must not be interpreted as super-oracle performance.

## Noise-stratified results

| stratum | mechanism mean | mechanism positive | practical mean | practical positive |
|---|---:|---:|---:|---:|
| low | 0.004502405738816629 | 129/256 | 0.0010648429994777606 | 115/256 |
| medium | 0.011251815711840004 | 137/256 | 0.009669766918786684 | 127/256 |
| high | 0.04194131937226334 | 146/256 | 0.02441683680765838 | 140/256 |

The estimated adaptive benefit is concentrated in the high-noise stratum. Low-noise practical benefit is near zero and its median is slightly negative.

## Model-identification diagnostics

These are secondary diagnostics, not the primary practical endpoint.

| arm | mean true-model posterior | top-1 correctness |
|---|---:|---:|
| outcome_discrim | 0.9558 | 0.9701 |
| placebo_discrim | 0.9024 | 0.9349 |
| geometry_v | 0.8822 | 0.9154 |
| random_fixed | 0.8803 | 0.9128 |
| oracle_model | 0.8729 | 0.9010 |

Frozen secondary posterior-loss contrasts were positive:

- `placebo_discrim - outcome_discrim`: mean 0.053397100290432396, interval [0.04062226833229389, 0.06671381257201373]
- `geometry_v - outcome_discrim`: mean 0.07365876522663183, interval [0.05915938892870189, 0.08838121990284432]

Thus outcome-dependent disagreement acquisition did improve model identification. The central unresolved question is whether that identification improvement yields robust predictive/economic value beyond strong validation-integrated geometry.

## Exploratory distribution diagnostics

These analyses were not part of the frozen decision rule and must not be used to revise the official result.

- The practical episode-difference distribution is heavy-tailed: quantiles approximately `[-1.491, -0.180, 0.000, 0.149, 1.275]` at the 0%, 5%, 50%, 95%, and 100% points.
- Ten percent trimmed mean practical contrast: approximately `0.00562`; interquartile trimmed mean: approximately `0.00158`.
- Ten percent trimmed mean mechanism contrast: approximately `0.01079`; interquartile trimmed mean: approximately `0.00589`.
- Episodes with low validation-signal scale have large normalized errors. In the lowest-scale group (`scale < 0.1`, 27 episodes), mean practical contrast was negative (approximately `-0.0409`) and mean geometry error was high (approximately `1.096`). For `scale >= 0.2`, mean practical contrast was approximately `0.00689`.
- The official mean is therefore sensitive to normalized-error scaling and tail episodes. This is a benchmark-design limitation, not a post hoc justification for changing the accepted result.

## Interpretation

1. **Mechanism evidence exists.** Real episode-specific outcomes provided measurable incremental value over a matched placebo using permuted outcomes. The lower interval barely exceeded the frozen margin (`0.0050155` versus margin `0.005`), so the pass is real under the frozen rule but not a large safety margin.
2. **Practical superiority is not established.** The adaptive method had the best mean error, but the frozen practical interval includes zero and negative values. Strong validation-integrated geometry remains a competitive control.
3. **Model identification improved more clearly than prediction.** This is consistent with the pilot warning that model-discrimination utility can optimize mechanism identification without necessarily improving predictive accuracy.
4. **The effect is regime-dependent.** Benefits are largest under high observation noise and weakest under low noise.
5. **The normalized endpoint is tail-sensitive.** Future benchmark design must separately preregister robustness endpoints or bounded/stable scaling rather than silently relying on a tail-sensitive mean.


## Post-archive errata

Two implementation/reporting defects were identified after the official artifacts were first archived. The original evidence and analysis artifacts remain immutable. Corrections are append-only in `results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_analysis_erratum.json` (SHA256 `efe5f15d5670deeffdf544372f93085f0852513be6da78cb305ebb866bb76f35`).

1. **Secondary-endpoint reporting omission.** The frozen analysis omitted bootstrap intervals for negative log posterior and top-1 correctness and omitted the preregistered descriptive labels. The erratum completes those frozen reporting requirements. Labels: `MECHANISM_ONLY` and `REGIME_DEPENDENT`.
2. **Model-order commitment metadata defect.** In 767 of 768 episodes, the recorded `model_order` stream commitment incorrectly used the episode index rather than the stratum index; episode 0 was correct. The actual model assignment stream used the correct stratum-indexed stream, so model balance, generated outcomes, metrics, replay of query behavior, and the official decision are unaffected. Only the commitment metadata is mislabeled. The correct stratum commitments are recorded in the erratum artifact.

Completed secondary identification contrasts from the erratum:

| contrast | mean | bootstrap interval | median |
|---|---:|---:|---:|
| negative log posterior: `placebo - outcome` | 0.09387606302516094 | [0.06163401201428563, 0.1277476813459836] | 0.0 |
| negative log posterior: `geometry - outcome` | 0.1254559651671119 | [0.08997103151832607, 0.1625663082189878] | approximately 0.0 |
| top-1 correctness: `outcome - placebo` | 0.03515625 | [0.016927083333333332, 0.0546875] | 0.0 |
| top-1 correctness: `outcome - geometry` | 0.0546875 | [0.03515625, 0.07552083333333333] | 0.0 |

These errata strengthen the model-identification interpretation but do not change the primary decision, estimands, margin, or validation evidence.

## Scientific constraints going forward

- No top-up validation of this benchmark is justified by the present result.
- No acceptance criterion, margin, endpoint scaling, acquisition coefficient, or contrast definition may be revised retroactively.
- Any MZIB-3 design must be a distinct preregistered benchmark and must not be tuned to make `outcome_discrim` win.
- The result supports further study of outcome-aware research policies, but does not yet justify claims of practical adaptive scientific intelligence or cross-episode research-policy learning.

## Artifact files

- `results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_evidence.jsonl.gz`
- `results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_analysis.json`
- `results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_replay.json`
- `results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_manifest.json`
- `results/mzib2_fmd_validation/mzib2_fmd_validation_official_v1_analysis_erratum.json`

