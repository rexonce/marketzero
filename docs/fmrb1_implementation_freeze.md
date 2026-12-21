# FMRB-1 Implementation Freeze

Date: 2026-12-21  
Protocol: `FMRB1-CAX-SCIENCE-v1.1`

## Freeze status

The FMRB-1 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

This freeze includes post-review corrections made before any validation root or validation outcome existed: sparse archive-gap preservation, close-time panel alignment, close-time quality audit alignment, spawn-safe worker initialization, validation-output overwrite prevention, user-owned download caching, exact 256-bit root handling, placebo-world residual consistency, development-anchored context scaling, and causal reference-market return construction. None of these changes altered the preregistered estimands, margin, validation cohort rule, action menu, or PASS/FAIL/INCONCLUSIVE decision rules.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb1.py`: `975a4bfcb54a5b67c5cf976c1c844bbbc6c201ec43cd4bae5c6b6298a0ba97d4`
- `docs/fmrb1_preregistration.md`: `864aa57ff8c7f04cb3afdc750168afb547f82710bd00ed39796655e8c674bc98`
- `data/fmrb1_data_manifest.json`: `1c9658a2948c10c0b5135e8ce00665f9cea4f472876f64f469531756cf35f8f8`
- development integrity JSON: `4f47b119f24a1a04ff797028b1fb431e4c51774f54688e5c18a73510402558a5`

The implementation freeze commit hash is the authoritative chained reference for these files.

## Canonical dataset

- Development assets: 18/18 present.
- Validation candidates considered: 39.
- Included validation assets: 35.
- Excluded before outcomes by deterministic quality rule:
  - `FTMUSDT`: coverage `0.67489`, maximum gap 3,202 bars, missing validation episodes.
  - `GLMRUSDT`: maximum gap 65 bars.
  - `IMXUSDT`: maximum gap 57 bars.
  - `MKRUSDT`: coverage `0.82410`, maximum gap 1,732 bars, missing validation episodes.

No exclusion used prediction performance or outcome information. Per-file SHA-256 hashes are in `data/fmrb1_data_manifest.json` and verified by `scripts/run_fmrb1_validation.py` before any official run. Raw files retain Binance open-time stamps; the benchmark panel and quality audit interpret them as completed-bar close time by shifting exactly one 4h bar.

## Development-only integrity evidence

Mechanical development test used BTC/ETH/SOL/XRP as ordinary development programs and NEO/AAVE only as pseudo-validation programs to exercise interfaces. These are public development assets; the result is not validation evidence and was not used for tuning. The exact JSON is committed at `artifacts/fmrb1_development_integrity.json` despite the generic artifact ignore rule because it is development-only integrity evidence, not a validation outcome.

- outcome rows: 1,944
- policy rows: 480
- nonnull reward fraction: 1.0
- exact replay equality: `true`
- outcome digest: `ce25b9d826e9aab708fb4264288e4a88fac91e7ad40457d8521b4e85f63935da`
- policy digest: `f7b0ea094c913bfbc717de397dc164a78d148f270a17ce46ab2049ad84858417`
- elapsed: 8.41 seconds with 4 worker processes
- projected official compute at same parallelism: about 80 seconds

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 974 tests passed.

Targeted FMRB tests cover:

- training labels fully realized before episode start;
- terminal boundary exclusion so episode rewards are strictly complete before the next monthly decision;
- close-time conversion of Binance open-time rows;
- exclusion of validation-asset pre-coverage experiment outcomes from controller memory;
- deterministic policy replay under one root;
- contextual-ridge small-sample fallback;
- repeated-block month bootstrap semantics;
- development-only context scaler anchoring;
- causal summed reference-market return construction;
- placebo residual consistency inside the permuted-context world.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation root commitment has been published yet.
- No official validation has run.
- No validation-cohort prediction outcome has been computed or inspected.
- This implementation does not authorize paper trading or live trading.
