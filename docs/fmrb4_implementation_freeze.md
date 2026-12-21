# FMRB-4 Implementation Freeze

Date: 2026-12-21
Protocol: `FMRB4-CONTRAST-SEL-v1.0`

## Freeze status

The FMRB-4 implementation, canonical validation-data manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation root exists yet, no validation-root commitment has been published, and no official validation has run.**

One pre-freeze protocol deviation must not be hidden: during an interface smoke test, reward/policy rows for eight validation episodes were accidentally computed and inspected before commitment. Those episodes — `A`, `AAL`, `ABNB`, and `ABT` in `2024-01` and `2024-02` — are quarantined from official evaluation under `docs/fmrb4_contamination_amendment.md`. The exposure was not used to tune the action menu, margin, contexts, controllers, selective threshold, contrasts, cohort, or decision rules. It did reveal an implementation defect in the evaluation dataframe accessor, which was fixed as a bug fix rather than a performance-driven design change. The original cohort-provenance metadata has been corrected before root commitment to disclose this limited exposure.

The maximum official evaluation count is therefore 14,727 asset/month episodes before missing-data exclusions, rather than the original 14,735 upper bound. The validation window, action menu, margin, contrasts, controller definitions, acceptance criteria, and decision rules are unchanged.

Implementation-hardening corrections before freeze include LF-explicit JSON evidence writing, exact 256-bit root parsing, published-commitment verification before validation, immutable-output refusal, canonical-build locking and overwrite refusal, deterministic gzip/manifest bytes, development/reference data hash verification, vectorized but memory-bounded joint asset/month-block bootstrap chunks, missing-data-preserving close-position handling, NaN-safe action selection fallbacks, and correction of the dataframe `diff` column/method collision.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb4.py`: `f61cc7cfd816c00111990ecdc9c95d6104f45952653ee0e32b713be4e04ad02e`
- `scripts/build_fmrb4_equity_data.py`: `707cbbd06b7194f53e5e7aac41bc2b8426b5ef290bac110e4684607cc28fe418`
- `scripts/run_fmrb4_development.py`: `0226992700ea64e502bea61d92d8ccb0f270b475c1bd4a418b38d7bf7820c616`
- `scripts/run_fmrb4_validation.py`: `769874fb5f8754380596cd9c2643f673224adc20e91ef4684912d11dbdd32bbb`
- `tests/test_fmrb4.py`: `7498c5d26cb2dcd2fd1f561fa80537fd3a3eec85cb880032ed2a6c9a02cb7907`
- `docs/fmrb4_preregistration.md`: `b81f2817c42ac2953f8382db741b186ffb39e841a3794020c3a07bb4d4f675fb`
- `docs/fmrb4_contamination_amendment.md`: `bc9bc240cf3dabbc6088fd802ef5fd514df628c5057010159b13550b6574ae7b`
- validation data manifest: `742620897327166ed7efb45f86177abd51fc234e399952366e5727c748ecd413`
- development/reference data manifest: `986434ba7a918c0e4035ce9bfb61a4fc1a2f2a29d5d1cdd01a986e074d5196e2`
- development integrity JSON: `aad7a28e3d758052b702b80740b13d29a0fc4ec220033cb3625e3820af8225aa`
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
- Per-file validation gzip and payload SHA-256 hashes are verified by `scripts/run_fmrb4_validation.py` before any official run.
- The dataset builder now refuses to overwrite existing canonical evidence unless `--force-rebuild` is explicitly used after provenance review; a build lock serializes concurrent builds.

The eligibility audit contains 503 historical members, of whom exactly 421 are eligible. Minimum eligible training coverage is 1.0, minimum training median dollar volume is 41,069,688.27, and minimum training return volatility is 0.008577. These are pre-2024 quality criteria only; they are not validation outcomes.

## Development-only integrity evidence

The mechanical development test uses only public development equities. `SLB` and `TGT` are treated as pseudo-validation programs solely to exercise interfaces. They are development assets, so this is not validation evidence and was not used for tuning. The exact JSON is committed at `artifacts/fmrb4_development_integrity.json` despite the generic artifact ignore rule because it is development-only integrity evidence, not a validation outcome.

- development fixture episodes: 4,750
- outcome rows: 4,750
- policy rows: 700
- non-null baseline reward fraction: 1.0
- exact policy replay equality: `true`
- exact bootstrap-evaluation replay equality: `true`
- outcome digest: `157a373f97076b854360dbd3a64a9400d4b806dc3668b23c2b21d98533400287`
- policy digest: `86161f29f5954b6ff49c30471da22e15fbb1b5451e9795e259da977b2ea3fea5`
- evaluation digest: `5bc1ba43433100f21d7b6c62d01cd73e15c6298f98f8c528f6ab9ba2de0bc516`
- elapsed: 49.48 seconds with 8 worker processes
- outcome computation: 5.12 seconds
- policy simulation: 43.30 seconds
- mechanical same-parallelism projection for all 44,745 computed development+validation episodes: about 48.24 seconds for outcome computation and about 407.92 seconds for policy simulation under linear memory scaling

The projection is only a feasibility screen, not a runtime guarantee. Official bootstrap evaluation adds additional memory-bound work, but the total remains far below the multi-hour resource budget.

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 1,043 tests were collected and passed. Pytest emitted warnings from pre-existing unrelated tests but no failure or error.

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
- exact 256-bit validation-root parsing, including hex encoding and rejection of short roots.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation-root commitment has been published yet.
- No official validation has run.
- Apart from the eight disclosed quarantined smoke-test episodes, no validation-cohort post-2024 outcome has been computed or inspected by this implementation work.
- The quarantine does not erase the fact that limited human exposure occurred; the official validation report must disclose it.
- This implementation does not authorize paper trading or live trading.
