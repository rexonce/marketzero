# FMRB-3 Implementation Freeze

Date: 2026-12-21
Protocol: `FMRB3-COMBO-EB-v1.0`

## Freeze status

The FMRB-3 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

This implementation follows the reviewed preregistration corrections: the frozen candidate audit is defined over LF bytes, and continuity is audited from the independently observed listing time or the 2022 acquisition boundary rather than the first cached row. Those corrections did not change the resulting 98-asset cohort, 2,248-episode count, action menu, causal estimands, margin, contrasts, or decision rules.

Implementation-integrity controls include hard-coded verification of the frozen candidate-audit, listing-scan, and entry-map hashes; exact manifest verification before validation; refusal to run before the published root commitment matches the supplied private root; refusal to overwrite canonical dataset or validation evidence; LF-explicit canonical/evidence CSV bytes; deterministic root-seeded replay; and embedded artifact/input hashes in the official evaluation metadata.

Implementation review produced two additional pre-outcome corrections: scaling windows for forward-label-free simple reversal/close-position signals now include the latest completed pre-episode bar, and JSON evidence writing now disables platform newline translation so archived hashes are LF-byte reproducible across operating systems. These corrections preceded any validation root or validation outcome and do not alter the scientific estimands, cohort, margins, contrasts, or decision rules.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb3.py`: `ca9c7a8885f5ebc2b4d451371ab31ddcc29916b7fc747de7ea4a58d9b6abab9b`
- `scripts/run_fmrb3_validation.py`: `01e83ed54a4e880e98bf88404ee0bde20d4306d825fd3223be1c36490ce561dc`
- `scripts/build_fmrb3_dataset.py`: `28f22ab71222297baabc8457b19632d0dbcf91ee0aca6e14a2d88d9ca563480e`
- `scripts/run_fmrb3_development.py`: `854081b526667e18e17c63ac112d736c1268d073a9e75b0a043eee7897774abe`
- `tests/test_fmrb3.py`: `24858a0824d8e23a3cdafe26729be323949c9f813633e9742a0e9b0edb2591e4`
- `docs/fmrb3_preregistration.md`: `8addc74df4a6738864f7f8e2baf08c498089220e3f3b39df14fc122cae985ecf`
- `data/fmrb3_data_manifest.json`: `cecfe64571bd64ae1c1a703365702332a85f4564f752dc35d5a432340eb259d0`
- development integrity JSON: `17a33067d08492acf21b0ec380b3fcd47e092bb5faed1991ddd1d1eb45c2a407`
- candidate universe audit CSV: `3d36fd9b428925f09a116e61f8f5253c476a8c3262d33954212054ce2b3effa6`
- frozen listing scan JSON: `e74a061ccbfdad0f796b41e414033af75d3bf9c39eb7bde84ae7b155989a18c0`
- frozen validation entry map JSON: `b5e3c7b8f29273480e0ea01419a33d5c409176c6146bd8d94ddb3e94feea8941`

The implementation freeze commit hash is the authoritative chained reference for these files.

## Canonical dataset

- Development assets: 18/18 present, with pre-2022 training history preserved where available.
- Fresh validation assets: exactly the frozen 98-asset cohort.
- Eligible validation episodes: exactly 2,248 under the staggered entry map.
- Deterministic excluded candidates remain excluded; no substitution or outcome-based selection occurred.
- Canonical files: 116 per-asset 4h CSVs plus the manifest.
- Per-file SHA-256 hashes are in `data/fmrb3_data_manifest.json` and are verified by `scripts/run_fmrb3_validation.py` before any official run.

The manifest-quality audit shows minimum coverage 0.998876, maximum gap 5 bars, minimum scored-episode coverage 1.0, minimum training-window coverage 0.997685, minimum training median dollar volume 105,649.82, and minimum training return volatility 0.016473. Raw files retain Binance open-time stamps; the benchmark panel and quality audit interpret them as completed-bar close time by shifting exactly one 4h bar.

## Development-only integrity evidence

Mechanical development test used BTC/ETH/SOL/XRP as ordinary development programs and NEO/AAVE only as pseudo-validation programs to exercise interfaces. These are public development assets; the result is not validation evidence and was not used for tuning. The exact JSON is committed at `artifacts/fmrb3_development_integrity.json` despite the generic artifact ignore rule because it is development-only integrity evidence, not a validation outcome.

- development fixture episodes: 354
- outcome rows: 3,894
- policy rows: 1,050
- nonnull reward fraction: 1.0
- exact policy replay equality: `true`
- exact bootstrap-evaluation replay equality: `true`
- evaluation digest: `626904b4aacec949e3e323cb1b8d2b5629b68f5ce3f8b9c359808d482fac9d49`
- outcome digest: `14647061b120d2ec6ce138657b01a0eb16627848e82dc7a06085677d5dc9777d`
- policy digest: `40ade343cfec16bfc04e3d2dea0c59028a9e0778d7c9cba0e242f6010ad41166`
- elapsed: 46.84 seconds with 4 worker processes
- mechanical same-parallelism projection for all 3,310 computed development+validation episodes: 437.98 seconds

The projection is only a feasibility screen, not a runtime guarantee. It is conservative in some dimensions and approximate in others because official policy simulation has a much larger validation-asset cross-section. It remains far below the multi-hour resource budget.

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 1,025 tests collected and passed.

Targeted FMRB-3 tests cover:

- exact preservation of the six FMRB-1/FMRB-2 atomic pipelines as the atomic subset;
- the expanded 11-action full menu and five causal combinations;
- the frozen 98-asset cohort, audit inclusion set, and exact entry map;
- rejection of validation assets lacking frozen entry months;
- training labels fully realized before episode start;
- terminal boundary exclusion so episode rewards are strictly complete before the next monthly decision;
- causal z-score combination semantics, the two-finite-component requirement, and inclusion of the latest completed pre-episode bar in simple-signal scaling;
- validation rows beginning exactly at the frozen staggered entry month;
- empirical-Bayes shrinkage of sparse asset residuals;
- close-time conversion of Binance open-time rows;
- exclusion of validation-asset pre-coverage experiment outcomes from controller memory;
- deterministic policy replay under one root;
- contextual-ridge small-sample fallback;
- repeated-block month bootstrap semantics, including joint asset/month-block duplication;
- development-only context scaler anchoring;
- causal summed reference-market return construction;
- placebo residual consistency inside the permuted-context world;
- placebo scaler anchoring to original unpermuted development memory;
- published-root commitment verification before official validation;
- frozen audit/listing-scan hash enforcement in the dataset builder;
- build-lock serialization plus refusal to overwrite canonical dataset evidence;
- preservation of missing bars rather than zero/flat-price imputation;
- exact sparse-observation fallback in `within_recent6`;
- deterministic per-episode oracle selection reporting;
- LF-byte JSON evidence writing;
- the frozen adaptive/combination decision taxonomy.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation root commitment has been published yet.
- No official validation has run.
- No validation-cohort prediction outcome has been computed or inspected.
- This implementation does not authorize paper trading or live trading.
