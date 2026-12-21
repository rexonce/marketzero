# FMRB-1 Implementation Freeze

Date: 2026-12-21  
Protocol: `FMRB1-CAX-SCIENCE-v1.1`

## Freeze status

The FMRB-1 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb1.py`: `c2cd97cd8171c6ec2caa0d19bd0901901330b09099df1d189a8417d59faaf7f0`
- `docs/fmrb1_preregistration.md`: `fe4f64d77b8c1a2a22ea8cef902919ea0bb5bfce84c1731cdd812847ff5bde2b`
- `data/fmrb1_data_manifest.json`: `58b5e6c6d64079804a66a137817f39a369c97d7e332b7c100e4b887df70ae8d8`
- development integrity JSON: `e44a0605a8e0862d076b2525cad81aa5e82fa33725acd41c51d7a7623c8c5bd1`

The implementation freeze commit hash is the authoritative chained reference for these files.

## Canonical dataset

- Development assets: 18/18 present.
- Validation candidates considered: 39.
- Included validation assets: 35.
- Excluded before outcomes by deterministic quality rule:
  - `FTMUSDT`: coverage `0.67489`, maximum gap 3,203 bars, missing validation episodes.
  - `GLMRUSDT`: maximum gap 64 bars.
  - `IMXUSDT`: maximum gap 56 bars.
  - `MKRUSDT`: coverage `0.82410`, maximum gap 1,733 bars, missing validation episodes.

No exclusion used prediction performance or outcome information. Per-file SHA-256 hashes are in `data/fmrb1_data_manifest.json` and verified by `scripts/run_fmrb1_validation.py` before any official run.

## Development-only integrity evidence

Mechanical development test used BTC/ETH/SOL/XRP as ordinary development programs and NEO/AAVE only as pseudo-validation programs to exercise interfaces. These are public development assets; the result is not validation evidence and was not used for tuning.

- outcome rows: 1,944
- policy rows: 480
- nonnull reward fraction: 1.0
- exact replay equality: `true`
- outcome digest: `18994c95d193d8c13c162593731f3fc51b915a9619320002974ea82e3c7be7c0`
- policy digest: `8539cb62d6427d7643c0126a3e29915733f995890375e63b0ad57fb0e07267a3`
- elapsed: 9.16 seconds with 4 worker processes
- projected official compute at same parallelism: about 87 seconds

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 970 tests passed.

Targeted FMRB tests cover:

- training labels fully realized before episode start;
- terminal prediction exclusion so episode rewards are known before the next decision;
- exclusion of validation-asset pre-coverage experiment outcomes from controller memory;
- deterministic policy replay under one root;
- contextual-ridge small-sample fallback;
- repeated-block month bootstrap semantics.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation root commitment has been published yet.
- No official validation has run.
- No validation-cohort prediction outcome has been computed or inspected.
- This implementation does not authorize paper trading or live trading.
