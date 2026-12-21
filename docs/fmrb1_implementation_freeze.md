# FMRB-1 Implementation Freeze

Date: 2026-12-21  
Protocol: `FMRB1-CAX-SCIENCE-v1.1`

## Freeze status

The FMRB-1 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

This freeze includes post-review corrections made before any validation root or validation outcome existed: sparse archive-gap preservation, close-time panel and quality-audit alignment, spawn-safe worker initialization, serialized/no-overwrite validation outputs, user-owned download caching, exact 256-bit root handling, placebo-world residual consistency, development-anchored context scaling, causal reference-market return construction, missing-data preservation, exact within-recent fallback semantics, complete action-column interfaces, and per-episode oracle diagnostics. None of these changes altered the preregistered estimands, margin, validation cohort rule, action menu, or PASS/FAIL/INCONCLUSIVE decision rules.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb1.py`: `fdd86cfe6e0744e9df0d56b07140dd377b2e7066da13500085308725feac1b8d`
- `scripts/run_fmrb1_validation.py`: `863246f5c2183f7ffdab47cee6cbeb095897ebadb539d8425947564c68d7a2f5`
- `scripts/build_fmrb1_dataset.py`: `782cd7dfafa24a3495fd5cb0bb812ca704a64aaadfd9d447b7495bed388bb3a8`
- `tests/test_fmrb1.py`: `5309ef2358c6b66c4fec96607b9eb717e10e5fa887f75e92aec3b99a9395fbd6`
- `docs/fmrb1_preregistration.md`: `864aa57ff8c7f04cb3afdc750168afb547f82710bd00ed39796655e8c674bc98`
- `data/fmrb1_data_manifest.json`: `1c9658a2948c10c0b5135e8ce00665f9cea4f472876f64f469531756cf35f8f8`
- development integrity JSON: `9d9b128be8351eba742b868efd3ea2919c3aa92cae5a9052cac54e68143fa82a`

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
- elapsed: 8.77 seconds with 4 worker processes
- projected official compute at same parallelism: about 83 seconds

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 977 tests passed.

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
- placebo residual consistency inside the permuted-context world;
- preservation of missing bars rather than zero/flat-price imputation;
- exact sparse-observation fallback in `within_recent6`;
- deterministic per-episode oracle selection reporting.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation root commitment has been published yet.
- No official validation has run.
- No validation-cohort prediction outcome has been computed or inspected.
- This implementation does not authorize paper trading or live trading.
