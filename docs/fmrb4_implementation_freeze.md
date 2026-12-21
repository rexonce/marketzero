# FMRB-4 Implementation Freeze

Date: 2026-12-21
Protocol: `FMRB4-CONTRAST-SEL-v1.0`

## Freeze status

The FMRB-4 implementation, canonical validation-data manifest, raw-close causality panel, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation root exists yet, no validation-root commitment has been published, and no official validation has run.**

The initially merged implementation-freeze revision was superseded before root generation by this causality-hardening revision. Because no root, commitment, or validation outcome existed when these defects were found, the changes are pre-commitment implementation bug fixes, not post-outcome design changes. The validation window, action menu, margin, contexts as scientific constructs, controller definitions, selective threshold, contrasts, cohort, acceptance criteria, and decision rules are unchanged.

One pre-freeze protocol deviation must not be hidden: during an interface smoke test, reward/policy rows for eight validation episodes were accidentally computed and inspected before commitment. Those episodes — `A`, `AAL`, `ABNB`, and `ABT` in `2024-01` and `2024-02` — are quarantined from official evaluation under `docs/fmrb4_contamination_amendment.md`. The exposure was not used to tune the action menu, margin, contexts, controllers, selective threshold, contrasts, cohort, or decision rules. It did reveal an implementation defect in the evaluation dataframe accessor, which was fixed as a bug fix rather than a performance-driven design change. The original cohort-provenance metadata has been corrected before root commitment to disclose this limited exposure.

The maximum official evaluation count is therefore 14,727 asset/month episodes before missing-data exclusions, rather than the original 14,735 upper bound.

Implementation-hardening corrections before freeze include:

- LF-explicit JSON evidence writing and `.gitattributes` protection for hash-critical text evidence;
- exact 256-bit root parsing and published-commitment verification before validation;
- immutable-output refusal, preflight validation scratch-collision rejection before evidence publication, atomic LF-byte validation CSV/JSON evidence writes with pre-existing scratch preservation, canonical-build locking, deterministic gzip/manifest bytes, and development/reference data hash verification;
- vectorized but memory-bounded joint asset/month-block bootstrap chunks;
- missing-data-preserving close-position handling and NaN-safe action-selection fallbacks;
- correction of the dataframe `diff` column/method collision;
- fixed pre-2024 scaling coordinates applied at ridge prediction time;
- pairwise-valid market variance for beta/correlation when asset histories are truncated;
- context-free contrast memory that retains valid reward rows even when contextual covariates are missing;
- root-derived deterministic tiebreak ordering for fixed, contrast, selective, and absolute action choices;
- dividend-unadjusted raw close for dollar-volume liquidity context, while adjusted OHLC remains in use for returns, rewards, and price signals;
- placebo context permutation restricted to context-complete rows so real and placebo regressions use identical reward samples;
- serialized raw-close builds, stale-lock cleanup after lock-write failure, and LF-explicit raw-close manifest writing.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb4.py`: `566d1eecaee40ac73aed105d610a45b3257577faacbdb405348c277e284888f4`
- `scripts/build_fmrb4_equity_data.py`: `0b708e98dcdffbf19cd9280fa33e976417ebc8bdf02836ffa5d33469d7a09db8`
- `scripts/build_fmrb4_raw_close_data.py`: `8253ba1db5e3149595ce34182128db31376e5eb9e31c843433d52ea829c34539`
- `scripts/run_fmrb4_development.py`: `dff5615682c66350c71dc71eb3ecc17c7ef0793fce37cc69aa14420801c69a11`
- `scripts/run_fmrb4_validation.py`: `1fe0adbf9144574ab00e0b203e48e047c71586c2ce401097927523f554ee75aa`
- `tests/test_fmrb4.py`: `ba557ff211d391459040561cc4746e2e94b4291e00151aaf6d18daefa6dc19c5`
- `docs/fmrb4_preregistration.md`: `b81f2817c42ac2953f8382db741b186ffb39e841a3794020c3a07bb4d4f675fb`
- `docs/fmrb4_contamination_amendment.md`: `bc9bc240cf3dabbc6088fd802ef5fd514df628c5057010159b13550b6574ae7b`
- validation data manifest: `742620897327166ed7efb45f86177abd51fc234e399952366e5727c748ecd413`
- development/reference data manifest: `986434ba7a918c0e4035ce9bfb61a4fc1a2f2a29d5d1cdd01a986e074d5196e2`
- raw-close manifest: `22f42d62f02079aa7b9c7066131562c1402734d6c1d79430066b357f88965114`
- raw-close gzip: `aa238f631aa65c0832b392cdeed77574771349aec5ccd18532af8302c91287dd`
- raw-close decompressed payload: `e65632ce32b0473e5ccc2318b6cba0bb0bbca67b7be1e8b3524151b2efb592dd`
- development integrity JSON: `663720edf062797f47ccf641c3de3120c983b36b70f7f4b57ebfa7c1d997abcd`
- validation assets JSON: `a897b21f50e559e14f5341b5d02e0b9813761a0e9f0a7c541850f4c1f496c8dc`
- candidate quality audit CSV: `47892f87fef54f6ff122aa70548eeea5ab9e6382a9feb16ba7e44e3de642d84b`
- cohort construction provenance JSON: `2db37bcec9060ca8ff2250ee7bd7a9c1797b1818d124d9934d87828ee5daa095`

The implementation freeze commit hash is the authoritative chained reference for these files.

## Canonical dataset

- Validation assets: exactly the frozen 421-asset cohort.
- Development/reference assets: 50 public development equities plus SPY calendar/reference data.
- Maximum official evaluation episodes after quarantine: 14,727 before missing-data exclusions.
- Canonical validation files: 421 deterministic gzip daily-bar CSVs plus `manifest.json`.
- Development/reference hashes: 51 plaintext CSVs indexed by `development_manifest.json`.
- Raw-close panel: one deterministic gzip wide CSV for the 421 validation assets plus the 50 non-overlapping development assets, indexed by `data/fmrb4_rawclose/manifest.json`.
- The raw-close panel uses Yahoo's split-adjusted but dividend-unadjusted daily close. Dollar volume is economically split-invariant when split-adjusted price is paired with split-adjusted share volume; the causal defect being corrected is dividend back-adjustment, not split adjustment.
- Per-file validation gzip/payload hashes and exact raw-close gzip/payload hashes are verified by `scripts/run_fmrb4_validation.py` before any official run.
- The dataset builders refuse to overwrite existing canonical evidence unless `--force-rebuild` is explicitly used after provenance review; build locks serialize concurrent equity-data builds.
- A forced rebuild check of the raw-close panel reproduced the same gzip, payload, and manifest hashes exactly.

The eligibility audit contains 503 historical members, of whom exactly 421 are eligible. Minimum eligible training coverage is 1.0, minimum training median dollar volume is 41,069,688.27, and minimum training return volatility is 0.008577. These are pre-2024 quality criteria only; they are not validation outcomes.

## Development-only integrity evidence

The mechanical development test uses only public development equities. `SLB` and `TGT` are treated as pseudo-validation programs solely to exercise interfaces. They are development assets, so this is not validation evidence and was not used for tuning. The exact JSON is committed at `artifacts/fmrb4_development_integrity.json` despite the generic artifact ignore rule because it is development-only integrity evidence, not a validation outcome.

- development fixture episodes: 4,750
- outcome rows: 4,750
- policy rows: 700
- non-null baseline reward fraction: 1.0
- exact policy replay equality: `true`
- exact bootstrap-evaluation replay equality: `true`
- outcome digest: `66291c8c516a03cf4cef5080290020c23d3b047666ff82f185328a6fa6ee6e0c`
- policy digest: `0e7a499f9b3afbb11967156ee4e3a604c15b50b119024fc685d1d0fc01e44c48`
- evaluation digest: `b1fbbcdfdba21a868124977905c4a837b3fb3ba9b169fc231e5868ef2320e0c7`
- elapsed: 30.15 seconds with 4 worker processes
- outcome computation: 4.76 seconds
- policy simulation: 24.36 seconds
- mechanical same-parallelism projection for all 44,745 computed development+validation episodes: about 44.84 seconds for outcome computation and about 229.47 seconds for policy simulation under linear memory scaling

The projection is only a feasibility screen, not a runtime guarantee. Official bootstrap evaluation adds additional memory-bound work, but the total remains far below the multi-hour resource budget.

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 1,059 tests were collected and passed. Pytest emitted warnings from pre-existing unrelated tests but no failure or error.

Targeted FMRB-4 tests cover:

- frozen protocol/action-menu invariants and exclusion of the exact momentum duplicate;
- terminal episode-boundary exclusion so next-month targets cannot enter monthly rewards;
- pre-episode context causality;
- validation-universe-only market reference construction;
- lambda-signal algebraic correctness;
- neutral zero-range close position while preserving truly missing data as missing;
- fixed pre-2024 feature-scaler anchoring;
- paired contrast construction and missing-row dropping;
- positive-mean baseline fallback;
- selective `z >= 1` logic;
- NaN-safe action selection without NaN capture by `argmax`;
- empirical-Bayes shrinkage of noisy asset effects;
- deterministic placebo context permutation;
- paired-frame keys and conservative bootstrap intervals;
- decision-taxonomy smoke behavior;
- exact contamination-quarantine membership and filtering;
- exact 256-bit validation-root parsing, including hex encoding and rejection of short roots;
- fixed scaling/clipping of raw contexts at ridge prediction time;
- pairwise-valid market variance for beta/correlation with truncated asset histories;
- preservation of valid context-free contrast reward history when context covariates are missing;
- use of dividend-unadjusted raw close in dollar-volume context;
- invariance of liquidity context to simulated future dividend back-adjustment;
- preservation of identical contextual training samples under placebo permutation;
- raw-close build-lock exclusion of concurrent builders;
- LF-only raw-close manifest bytes;
- stale-lock cleanup when raw-close lock creation fails;
- atomic LF-byte validation CSV writes;
- preservation of pre-existing validation CSV/JSON scratch evidence;
- preflight rejection of validation scratch collisions before final evidence publication;
- preservation of pre-existing equity/raw-close build scratch evidence;
- root-derived deterministic tiebreak ordering.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation-root commitment has been published yet.
- No official validation has run.
- Apart from the eight disclosed quarantined smoke-test episodes, no validation-cohort post-2024 outcome has been computed or inspected by this implementation work.
- The quarantine does not erase the fact that limited human exposure occurred; the official validation report must disclose it.
- This implementation does not authorize paper trading or live trading.
