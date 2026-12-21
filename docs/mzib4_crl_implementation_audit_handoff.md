# MZIB-4 implementation audit and validation handoff

## Freeze status

This document records the development-only implementation freeze for `MZIB4-CRL-SCIENCE-v1.0`. It does not authorize or describe official validation by itself. No validation root existed when the development seal was produced, no validation outcome has been produced, and no official analysis has been inspected.

- Preregistration SHA256: `20cfdb479dc6f88952b29d621a82512fe45971982a4800ea7f0033aee998871a`
- Module SHA256 at final development evidence generation: `147fc04be2286cc1708e1514ee567fd3c9ee3b053724bbb355f2c1abcc9e8215`
- Development root: `mzib4-crl-development-root-v1`
- Development programs/episodes: 16 programs, 192 episodes each, exactly 4 programs per regime
- Validation design: 128 programs, 192 episodes each, exactly 32 programs per regime

## Scientific scope

MZIB-4 tests whether scalar noisy experiment feedback lets a noncontextual empirical-mean controller learn which posterior-weighting power to use inside persistent latent research regimes. The regimes are correct Gaussian, heavy-tailed noise, mean-misspecified, and low-noise correct-model worlds. The primary endpoint is noiseless validation error, but the controller never sees that endpoint.

This remains within-program cross-episode adaptation. It is not cumulative cross-program meta-learning, contextual regime inference, symbolic regime discovery, question discovery, market alpha, or financial superintelligence.

## Development evidence seal

Public development evidence was regenerated after review hardening and replayed exactly. These artifacts are development-only and nonconfirmatory.

- evidence SHA256: `431dc002820d08872ec34fc52cd6d328c51b05070a131a96d24a5c3f1ba7a1b5`
- evidence compressed bytes: `3357883`
- development manifest SHA256: `fc5a122e01a259542f329aaeff8bd96c33623dd0567a9dff627f89ab0d6a4644`
- analysis SHA256 from exact replay: `c2ff5075e4316f71bdd95619fcbcc876079c7589a1af0a1366d2a86af3247f5e`
- exact replay: **true**, zero episode mismatches and zero controller mismatches

The corrected review-hardened implementation changed only analysis/replay integrity and diagnostics, not episode generation. A row-wise comparison against the immediately preceding pre-correction development evidence found zero differences in comparable episode rows or controller rows after excluding the expected module/git provenance fields.

## Integrity verification

Focused MZIB-4 tests passed: **22/22**. The full repository suite was run to 100% completion with exit code 0. Coverage includes:

- balanced persistent regime schedules and balanced model-family orders;
- stream independence across roles, episodes, and phases;
- symmetric odd heavy-tail noise transformation;
- power-zero uniform geometry and monotone power sharpening;
- finite metrics/rewards in all regimes;
- no use of noiseless errors in controller trajectories;
- no use of unchosen arm rewards in controller trajectories;
- sensitivity to previously chosen rewards;
- memory reset and initial sweep at program boundaries;
- correct label-permutation-to-semantic-power mapping;
- no use of regime labels in controller choices;
- validation-input isolation from acquisition and feedback;
- feedback-input isolation from acquisition and noiseless validation error;
- small end-to-end evidence generation, validation, exact replay, required diagnostics, and invalid replay on corrupted evidence;
- reward-tie agreement and missing-signal-scale diagnostic edge cases.

Numerical generation, sealing, replay, and validation entrypoints force `OPENBLAS_CORETYPE=Nehalem` and `OPENBLAS_NUM_THREADS=1` before importing NumPy. Development evidence metadata records active architecture `Nehalem`, one thread, one backend, Python `3.10.12`, NumPy `2.2.6`, and OpenBLAS `0.3.29`.

## Review hardening after the initial freeze

Devin Review findings led to these pre-validation corrections:

1. validation replay roots must be passed through owner-only `--root-file`, not positional process arguments;
2. replay mismatch now yields `INVALID` rather than a scientific verdict and causes nonzero CLI exit;
3. the replay CLI can compare a published official analysis artifact with the freshly recomputed canonical analysis digest;
4. generation and replay now have separate three-hour phase clocks, matching the preregistration;
5. required secondary diagnostics were added for simple-control contrast, oracle gaps, exploration/selection counts, reward-error alignment, coefficient fallbacks, nonfinite metrics, and validation-scale degeneracy;
6. tied maximum rewards are treated correctly in reward/error agreement diagnostics;
7. missing or nonfinite validation scales no longer make diagnostic serialization fail with NaN.

All corrections were made before any validation root existed.

## Development outcome warning

Development analysis is nonconfirmatory and must not be used to tune the frozen design. Its overall decision was **INCONCLUSIVE**. Primary means were:

- `fixed_p1 - meta_epsilon`: `0.015808138249161552`, interval `[0.0035124848986546634, 0.030464533999451916]`;
- `uniform_random - meta_epsilon`: `0.009204830590306376`, interval `[-0.0037603895749082233, 0.021900262032111782]`.

Development reward/error alignment was high within episodes, but adaptation remains uncertain because only 16 independent programs exist. These results do not justify changing the benchmark and do not invalidate validation; the validation design has eight times as many independent programs.

## Resource projection

Measured development generation wall time was approximately `103.1` seconds for 12,288 counterfactual policy episodes using 8 workers under high background capture load. Naive linear projection for 98,304 validation policy episodes is approximately 14 minutes before replay and analysis. Development evidence compressed size is about 3.36 MB, projecting to about 27 MB for validation, below the 100 MiB cap including sidecars. Development replay peak parent RSS was approximately 200 MB; naive validation projection is below the conservative 4 GiB validation-runner memory cap. Validation is expected to take well under the separate 3-hour generation and 3-hour replay caps.

## Validation boundary

Official validation may start only after all of the following:

1. this implementation freeze is committed and publicly visible;
2. a private 256-bit validation root is generated outside the repository with owner-only permissions as exactly 64 lowercase hexadecimal characters;
3. only the SHA256 of the exact 64 lowercase hexadecimal root characters is committed publicly before validation;
4. the guarded validation runner verifies the root commitment, root file location/permissions, development manifest digest, development evidence digest, exact development replay, pinned numerical backend, and unchanged module digest;
5. validation is run exactly once with label `official_v1` or another unused immutable label;
6. no outcome-dependent repair, top-up, or rerunning is permitted.

The private root must never be printed, committed, copied into the repository, or included in evidence.

## Important limitations carried forward

- Programs are synthetic and the regime mixture is frozen, not a claim about the frequency of real research regimes.
- The controller is noncontextual and memory resets across programs.
- Reward remains noisy even after subtracting nominal noise variance; finite-sample cross-terms and denominator noise remain.
- The inference procedure knows the nominal noise scale and finite model library even when noise or mean structure is misspecified.
- Feedback inputs are fixed evaluator inputs rather than a realistic self-selected benchmark.
- PASS would support only within-program scalar-feedback adaptation in this frozen mixture.
- FAIL would not prove cross-episode learning impossible; INCONCLUSIVE would not be evidence of no effect.
- Synthetic validation cannot establish market alpha, cumulative scientific meta-learning, question discovery, or trading readiness.
