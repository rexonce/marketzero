# MZIB-3 official validation analysis

## Official decision

**PASS** under the frozen `MZIB3-PG-SCIENCE-v1.0` decision rules.

This is a narrow scientific result: inside this finite, correctly specified, linear-Gaussian synthetic benchmark, posterior-weighted prediction-oriented experiment geometry showed measurable value from outcome feedback, and correct target-outcome coupling improved episode-specific experiment selection relative to the independent-world ghost control. It is **not** evidence of cross-episode research-policy learning, question discovery, market alpha, paper-trading readiness, or financial superintelligence.

## Chain of custody

- implementation freeze commit reviewed clean: `8a05e4f288b4ee657caf83e2626eec564e4ca110`
- validation-root commitment commit: `23dd32d0b39fdd6d7a833e62a590658492934cda`
- authoritative public commitment timestamp: `2026-12-20T20:53:08Z`
- validation generation start recorded in manifest: `2026-12-20T20:53:33.197336+00:00`
- validation root commitment SHA256: `59fc77c40bb4f06ca12d7ca078bf9eaf70c5710331889a005076fa50cbde9b30`
- diff from implementation freeze to commitment commit: only `docs/mzib3_pg_validation_root_commitment.json`
- preregistration SHA256: `813c8363cf6e0f8c64a42f1d1a8835a87200d9c8a5064f4260e2fadef2147fe1`
- frozen module SHA256: `cee770018becbb88bb55912977d5c8b865fa1886f9b8ed9f31ff870269622dbf`
- episodes: exactly `768`, with `256` per noise stratum
- compressed evidence bytes: `16239356`, below the 100 MiB cap
- wall time: `67.6632458959939` seconds, below the 3-hour cap
- maximum RSS recorded by runner: `258093056` bytes
- exact replay: **true**, zero mismatches out of 768 episodes
- active numerical backend in evidence: OpenBLAS `Nehalem`, one thread, one backend, threadpoolctl `3.7.0`
- private validation root occurrences in repository scan after validation: `0`

Artifact hashes:

- evidence SHA256: `d958091e7bc85e57f41346aaa3d5b0b66aecb70af1645b6e7b95bbbcfaa35437`
- analysis SHA256: `951bfd47ea5d23bd49de2242c01b40ca9deb0193c613d631c7c69eadc8f6f732`
- replay SHA256: `5a257a22a44840ef5350857ee943e8296fb77d2ceb6e792d50263aedd5c37a37`
- manifest SHA256: `4e68b8ffd4c6c228b8a29acb3a948433ca07aec33446a338d86371114833d7ba`
- append-only post-hoc sensitivity SHA256: `47679e81713980910e3e133420b511abb290e29de5b4cf94ba845f57f432668a`

## Primary frozen outcomes

Positive values favor the second named adaptive mechanism.

| contrast | mean | 95% bootstrap interval | positive / negative / zero episodes | frozen decision |
|---|---:|---:|---:|---|
| feedback value: fixed minus posterior geometry | `0.014839700079019988` | `[0.005557917172623996, 0.024530945307938146]` | `443 / 325 / 0` | **PASS** |
| episode-specific coupling: ghost minus posterior geometry | `0.01767926626557004` | `[0.00579877428759332, 0.03066370140964569]` | `383 / 339 / 46` | **PASS** |
| disagreement increment: posterior geometry minus posterior disagreement | `0.011212970404880543` | `[0.0011581234582304278, 0.02122321713240402]` | `390 / 362 / 16` | **INCONCLUSIVE** |

Overall feedback decision: **PASS**, because both feedback value and episode-specific coupling PASS under the frozen rules.

Arm mean normalized predictive errors:

| arm | mean error |
|---|---:|
| posterior disagreement | `0.21374574091171605` |
| posterior geometry | `0.22495871131659664` |
| fixed geometry | `0.23979841139561664` |
| ghost posterior geometry | `0.24263797758216668` |
| oracle model | `0.24811158777137834` |
| random fixed | `0.27781208818620695` |

The oracle is not a strict ceiling: it selects correct-model parameter-estimation geometry while final prediction remains Bayesian model averaging.

## Mechanism-identification secondary outcomes

Target-coupled posterior geometry improved mechanism identification relative to ghost replay:

- posterior-loss contrast ghost minus posterior: mean `0.020483681020347786`, interval `[0.006257000660533865, 0.03470676227823575]`;
- negative-log-posterior contrast ghost minus posterior: mean `0.04978440260077497`, interval `[0.010380411007257952, 0.09030383955283727]`;
- top-1 correctness posterior minus ghost: mean `0.026041666666666668`, interval `[0.00390625, 0.048177083333333336]`.

The explicit disagreement acquisition arm showed strong mechanism-identification improvement relative to posterior geometry:

- posterior-loss posterior minus disagreement: mean `0.05559460190645878`, interval `[0.042430137882044555, 0.06913545952732333]`;
- negative-log posterior minus disagreement: mean `0.09328082400785903`, interval `[0.05593767124742302, 0.13096840260351295]`;
- top-1 disagreement minus posterior: mean `0.037760416666666664`, interval `[0.01953125, 0.055989583333333336]`.

However its frozen predictive-error increment did **not** cross the practical margin. Mechanism identification and predictive value remain distinct.

## Essential robustness caveats

The official PASS is exact under the frozen endpoint, but it is not a robust license for broad claims. Frozen descriptive labels were:

`DISAGREEMENT_INCONCLUSIVE`, `REGIME_DEPENDENT`, `TAIL_SENSITIVE`, `LOW_SIGNAL_UNSTABLE`.

Important details:

1. Both primary lower bounds are close to the margin `0.005`: feedback lower `0.0055579`, coupling lower `0.0057988`.
2. Coupling median episode difference is exactly `0.0`; only 383 episodes are positive while 339 are negative and 46 are zero.
3. Coupling is tail-driven: untrimmed mean `0.0176793`, 10% trimmed mean `0.0050604`, interquartile-trimmed mean `0.0034987`.
4. Feedback is less fragile but still tail-sensitive: untrimmed mean `0.0148397`, 10% trimmed mean `0.0102774`, interquartile-trimmed mean `0.0088688`.
5. In the 20 lowest-signal episodes (`validation_signal_scale < 0.1`), coupling mean is very large positive (`0.2061901`) but median is negative (`-0.0649006`); those 20 episodes contribute about `0.0053695` to the pooled coupling mean.
6. Noise-stratum means differ. Coupling means are low `0.0104922`, medium `0.0081951`, high `0.0343505`. Feedback means are low `0.0068172`, medium `0.0163496`, high `0.0213523`.

## Explicitly post-hoc sensitivity analyses

These analyses were computed after validation for interpretation only. They do not alter the frozen decision and must not be used as acceptance criteria.

Excluding the lowest-signal group (`<0.1`):

- feedback mean `0.012610788446076611`, descriptive stratified bootstrap interval `[0.004191009585944624, 0.02130301606947216]`;
- coupling mean `0.012638870622247477`, descriptive interval `[0.0030277346339557284, 0.022674882664545964]`.

Restricting to episodes with validation signal scale at least `0.2`:

- feedback mean `0.014155432920737572`, descriptive interval `[0.006216539855872563, 0.022248972243128738]`;
- coupling mean `0.007991265876661994`, descriptive interval `[-0.00007912900081010914, 0.01614386868549563]`.

Thus the coupling PASS is especially dependent on normalized-error behavior in low-signal/heavy-tail episodes. Feedback appears more robust at moderate/high signal scale, but the pooled frozen PASS should still be interpreted cautiously.

A descriptive scale-weighted (unnormalized RMSE difference) analysis gives smaller means: feedback `0.00605195`, coupling `0.00342660`, disagreement increment `0.00396078`. These are not preregistered endpoints.

## Explicitly post-hoc model-family breakdown

| true model | feedback mean | coupling mean | disagreement increment mean |
|---|---:|---:|---:|
| linear | `-0.001857735315907658` | `0.03254571628096276` | `0.026265723706821443` |
| interaction | `0.03081820811142526` | `0.0036465217102035785` | `-0.0018985334487639132` |
| hinge | `0.006285820227270616` | `-0.0007928912232811869` | `0.020043307097534786` |
| sine | `0.024112507293291733` | `0.03531771829439501` | `0.0004413842639298538` |

This is strongly regime-dependent. The pooled effect is not uniform across model families.

## Interpretation

What is supported within the frozen benchmark:

1. Outcome feedback had measurable predictive value relative to strong fixed validation-integrated geometry.
2. Correct coupling to the target episode's outcomes mattered relative to an independent same-family donor replay control.
3. Posterior-weighted geometry is therefore not merely reproducing fixed geometry or coherent but target-independent exploration in this environment.

What is not established:

1. robustness of the coupling effect under alternative error weighting or low-signal exclusion;
2. cross-episode research-policy learning;
3. discovery of new scientific questions;
4. exact EPIG optimality;
5. usefulness under misspecified models, nonstationary markets, or real financial noise;
6. economic profitability or paper-trading readiness.

The contrast measures within-family episode-specific coupling because the ghost donor is given the true model family. It does not isolate the value of model-family identification. It also cannot fully separate coefficient-driven coupling from sensitivity to noise realizations.

## Scientific consequence

This is the first frozen primary-feedback PASS in the strong-control MZIB-0.2/MZIB-1/MZIB-2/MZIB-3 series. The correct response is not triumphal scaling. The next loop should treat the result as narrow, tail-sensitive evidence for within-episode adaptive experiment selection and should independently preregister a distinct benchmark that probes the failure modes exposed here: normalized-error tail sensitivity, coefficient-versus-noise coupling, exact prediction-oriented information gain, and cross-episode accumulation of research-policy skill.

No acceptance criterion, endpoint, acquisition coefficient, benchmark code, evidence, or analysis artifact was revised after validation. No top-up validation is permitted under this protocol.
