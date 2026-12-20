# MZIB-4 official validation analysis

## Official decision

**INCONCLUSIVE** under the frozen `MZIB4-CRL-SCIENCE-v1.0` decision rules.

The adaptive epsilon controller showed descriptive positive mean improvement over both fixed `p1` and uniform random selection, but the fixed-`p1` primary contrast did not cross the frozen practical margin. The uniform contrast did cross the margin. Because both primary contrasts are required for PASS, the official result is INCONCLUSIVE. It is neither proof of practical adaptive superiority nor proof that adaptation is useless.

This benchmark tests within-program feedback-strength selection among four fixed estimator exponents in persistent synthetic regimes. It does **not** establish cross-program cumulative meta-learning, experiment-design intelligence, question discovery, market alpha, paper-trading readiness, or financial superintelligence.

## Chain of custody

- implementation freeze commit reviewed clean: `5571bcd4fbca0a575f4ec36e3a237145b76e8323`
- validation-root commitment commit: `809275c64cba404b9784d26107199c00e696de3a`
- authoritative public commitment timestamp: `2026-12-20T22:21:08Z`
- validation generation start recorded in manifest: `2026-12-20T22:23:18.665094+00:00`
- diff from implementation freeze to commitment commit: only `docs/mzib4_crl_validation_root_commitment.json`
- validation root commitment SHA256: `4a4a46d5374892c004839e0e53b87f579148e9e295341b901e55a734d799436a`
- preregistration SHA256: `20cfdb479dc6f88952b29d621a82512fe45971982a4800ea7f0033aee998871a`
- frozen module SHA256: `147fc04be2286cc1708e1514ee567fd3c9ee3b053724bbb355f2c1abcc9e8215`
- programs: exactly `128`, exactly `32` per regime; episodes per program: `192`
- compressed evidence bytes: `26849884`, below the 100 MiB cap
- wall time: `1679.9850732250052` seconds, below the 3-hour cap
- maximum RSS recorded by runner: `922656768` bytes
- exact replay: **true**, zero episode mismatches and zero controller mismatches
- canonical analysis-object digest independently matched replay digest `e838b6042aba6d5097e4d91ba49ffc027fb141bc358bf022e5d25885dae09cf6`
- private validation root occurrences in repository scan after validation: `0`

Artifact hashes:

- evidence SHA256: `34d260afdd0bebf2b21553eabfbef82c40eea58c92c0d5058e99c76d9b1b4069`
- analysis SHA256: `42715d36f06cf37e74007c565b66e8ea9f51463ba0953ed8d0427a47748e194c`
- replay SHA256: `2f687b92837202d5263e3e75313a96d327aeadc3d1ac59857e775ae4ed62e967`
- manifest SHA256: `9a99efc94587f1fb0c33c4d2d01dfda8e0717ff694ee59c8b07bf5ec0e068c0a`
- append-only post-hoc sensitivity SHA256: `0630af174605d2839658babe0cd3537a83812b30bf8408ba0d007f4ffd3e2d65`

## Primary frozen outcomes

Positive values favor `meta_epsilon`.

| contrast | mean | 95% bootstrap interval | frozen decision |
|---|---:|---:|---|
| fixed `p1` minus meta | `0.00833231531572743` | `[0.0047037482699384325, 0.011962195314872701]` | **INCONCLUSIVE** |
| uniform random minus meta | `0.010326158783215291` | `[0.006714678114055568, 0.013841897752628451]` | **PASS** |

The fixed-`p1` lower bound is only `0.000296` below the margin `0.005`, but the frozen rule does not permit rounding this up to PASS. The result remains INCONCLUSIVE.

Final-quarter mean normalized errors:

| controller | mean error |
|---|---:|
| oracle per episode | `0.28537085698523845` |
| oracle best fixed | `0.33039279648647774` |
| meta epsilon | `0.339660894796255` |
| sweep then greedy | `0.3429639466447271` |
| fixed label0 | `0.34569918024607516` |
| fixed p0 | `0.3470571652356955` |
| fixed p1 | `0.3479932101119824` |
| fixed p05 | `0.34867730284135795` |
| fixed p2 | `0.34872267550347924` |
| uniform random | `0.3499870535794703` |

The oracle-best-fixed gap for meta was `0.009268098309777234`; the oracle-per-episode gap was `0.05429003781101657`. The oracle policies are diagnostics, not attainable causal controllers.

## Secondary frozen control

The non-exploring sweep-then-greedy control did not establish a reliable difference from epsilon adaptation:

- sweep-then-greedy minus meta mean `0.0033030518484721185`;
- interval `[-0.0006818963724990739, 0.007288528629224928]`;
- decision INCONCLUSIVE.

Thus the value of the epsilon-exploration component itself remains unproven even though the pooled adaptive controller beat uniform random.

## Regime dependence

Regime-level fixed-`p1` minus meta means were:

| regime | fixed p1 minus meta | uniform minus meta | interpretation |
|---|---:|---:|---|
| correct Gaussian | `-0.012003895194202264` | `-0.002697448346634301` | adaptive controller was worse than fixed p1 |
| heavy-tail noise | `-0.0006588063980874272` | `0.010156885449566824` | no fixed-p1 gain; mostly better than uniform |
| low-noise correct | `0.0007256781340199204` | `0.0012317343039338006` | very small positive differences |
| misspecified mean | `0.045266284721179495` | `0.03261346372599484` | large adaptive gain |

Final-quarter meta selection fractions show the same mechanism split:

- correct Gaussian: `p0 21.5%`, `p05 8.9%`, `p1 24.8%`, `p2 44.9%` — the controller frequently failed to settle on the generally appropriate `p1` policy;
- heavy-tail noise: `p0 29.6%`, `p05 26.4%`, `p1 25.7%`, `p2 18.2%` — selection remained diffuse;
- low-noise correct: `p0 16.0%`, `p05 25.7%`, `p1 25.2%`, `p2 33.2%`;
- misspecified mean: `p0 83.3%`, with much smaller mass on the other arms — the controller usually identified the intended unweighted/robust direction.

A diagnostic comparison of each program's final-quarter modal meta policy with the oracle-best-fixed policy gave modal match rates of `12.5%` in correct Gaussian, `31.25%` in heavy-tail noise, `34.375%` in low-noise correct, and `90.625%` in misspecified mean. Oracle-best-fixed is itself a noisy diagnostic because it is selected using realized finite-episode errors, so these rates are descriptive rather than exact regime-identification accuracy.

Reward/error alignment remained high within episodes: mean correlations were approximately `0.861` correct Gaussian, `0.850` heavy-tail, `0.808` low-noise, and `0.952` misspecified mean. This does not imply correct cross-episode arm inference: scalar feedback can rank arms well inside an episode while still being too noisy or biased across episodes to identify the persistent best policy.

## Explicitly post-hoc sensitivity analyses

These analyses are append-only diagnostics computed after validation. They do not alter the frozen endpoints, margins, decision, evidence, or analysis artifacts.

Distribution summaries for program-level fixed-`p1` minus meta differences:

- positive/negative/zero programs: `76 / 51 / 1`;
- mean `0.0083323`, median `0.0018157`;
- 10% trimmed mean `0.0076896`;
- interquartile-trimmed mean `0.0035652`.

For uniform minus meta:

- positive/negative/zero programs: `84 / 44 / 0`;
- mean `0.0103262`, median `0.0050608`;
- 10% trimmed mean `0.0102858`;
- interquartile-trimmed mean `0.0079358`.

The uniform result is therefore less tail-fragile than the fixed-`p1` result. That does not rescue the primary fixed-`p1` contrast.

Leave-one-regime-out descriptive bootstrap means for fixed-`p1` minus meta were:

| omitted regime | mean on remaining programs | descriptive interval |
|---|---:|---:|
| correct Gaussian | `0.015111052152370663` | `[0.010741341232977904, 0.019580460520536115]` |
| heavy-tail noise | `0.01132935588699905` | `[0.008507860915212481, 0.01404858283532368]` |
| low-noise correct | `0.010867861042963266` | `[0.006127954955567116, 0.015666956344368283]` |
| misspecified mean | `-0.003979007819423257` | `[-0.00825275342481873, 0.00041743806494390123]` |

This is the central robustness caveat: the pooled fixed-`p1` benefit is not regime-general. It is strongly positive in misspecified-mean programs, negative in correct-Gaussian programs, and near zero in the other two regimes. Without the misspecified regime, the descriptive pooled effect is negative.

## Integrity diagnostics

No coefficient fallbacks occurred. Maximum coefficient draws were `3`. There were zero nonfinite policy metrics and zero degenerate validation signal scales. Minimum validation signal scale was `0.04418363560867345`. Exploration rates were close to the frozen epsilon value: about `9.4–10.1%` depending on regime.

## Interpretation

What is supported within this frozen synthetic benchmark:

1. Adaptive selection was descriptively better than the menu average and clearly beat uniform random selection by the frozen practical margin.
2. In the misspecified-mean regime, feedback often contained enough persistent signal for the controller to concentrate on `p0`, producing a large improvement over fixed `p1`.
3. The reward channel was causally valid and strongly aligned with within-episode predictive error.

What is not established:

1. practical superiority over fixed `p1` under the frozen primary rule;
2. regime-general adaptation;
3. incremental value of epsilon exploration relative to non-exploring sweep-then-greedy adaptation;
4. correct feedback-strength selection in correctly specified Gaussian regimes;
5. cross-program cumulative meta-learning or transfer;
6. selection of experiment designs rather than estimator feedback exponents;
7. robustness to alternative reward scaling or noise models;
8. market alpha, economic utility, or paper-trading readiness.

## Scientific consequence

The result is a narrow, regime-dependent adaptive signal plus a clear failure of regime generality. It must not be narrated as a near-PASS success. The correct scientific interpretation is that simple scalar-feedback adaptation can exploit strongly misspecified regimes but can also actively hurt performance in correctly specified regimes where the reward signal does not reliably identify the best exponent.

No acceptance criterion, endpoint, controller coefficient, benchmark code, evidence, or analysis artifact was revised after validation. No top-up validation, root rotation, selective subset replacement, or outcome-dependent repair is permitted under this protocol.

The next research loop should treat this as evidence about a specific mechanism boundary. A future benchmark may study cross-program transfer or better posterior/hierarchical controllers, but it must be independently preregistered and must not reuse this validation outcome to tune hidden benchmark parameters merely to make adaptive methods win.
