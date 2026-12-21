# FMRB-3 Implementation Freeze

Date: 2026-12-21
Protocol: `FMRB3-COMBO-EB-v1.0`

## Freeze status

The FMRB-3 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

This implementation follows the reviewed preregistration corrections: the frozen candidate audit is defined over LF bytes, and continuity is audited from the independently observed listing time or the 2022 acquisition boundary rather than the first cached row. Those corrections did not change the resulting 98-asset cohort, 2,248-episode count, action menu, causal estimands, margin, contrasts, or decision rules.

Implementation-integrity controls include hard-coded verification of the frozen candidate-audit, listing-scan, and entry-map hashes; exact manifest verification before validation; refusal to run before the published root commitment matches the supplied private root; refusal to overwrite canonical dataset or validation evidence; LF-explicit canonical/evidence CSV bytes; deterministic root-seeded replay; and embedded artifact/input hashes in the official evaluation metadata.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb3.py`: `25ba9ef6a2b205810a434685169db4553264f114e45a37d457d84b95a435ec9a`
- `scripts/run_fmrb3_validation.py`: `01e83ed54a4e880e98bf88404ee0bde20d4306d825fd3223be1c36490ce561dc`
- `scripts/build_fmrb3_dataset.py`: `28f22ab71222297baabc8457b19632d0dbcf91ee0aca6e14a2d88d9ca563480e`
- `scripts/run_fmrb3_development.py`: `1b15d94615bd1422bcd9efa975797cec20209a96d9259c90ccd07ec1214c0307`
- `tests/test_fmrb3.py`: `9e9da3cd0c57c48b24e049673ecb52d7980d48b3b9ee01ed938920a573b2083b`
- `docs/fmrb3_preregistration.md`: `8addc74df4a6738864f7f8e2baf08c498089220e3f3b39df14fc122cae985ecf`
- `data/fmrb3_data_manifest.json`: `cecfe64571bd64ae1c1a703365702332a85f4564f752dc35d5a432340eb259d0`
- development integrity JSON: `5540ea66595a4e98969fba03c66b24744dd0c089b2839c405c6b52f9e5a2509f`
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
- evaluation digest: `399fe746e27d8e1ff03137c58405f7cf2c37f2da952faae568326851a3574fbd`
- outcome digest: `4c27d2566918d3351c9f1af93cf50f1d9941491aa556dab24eb05b0f95005193`
- policy digest: `ad6200f9a8d6b9f3377eb4e4aa5f42276e14ec29467046fde0888308247b5ae1`
- elapsed: 52.11 seconds with 4 worker processes
- mechanical same-parallelism projection for all 3,310 computed development+validation episodes: 487.25 seconds

The projection is only a feasibility screen, not a runtime guarantee. It is conservative in some dimensions and approximate in others because official policy simulation has a much larger validation-asset cross-section. It remains far below the multi-hour resource budget.

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 1,023 tests collected and passed.

Targeted FMRB-3 tests cover:

- exact preservation of the six FMRB-1/FMRB-2 atomic pipelines as the atomic subset;
- the expanded 11-action full menu and five causal combinations;
- the frozen 98-asset cohort, audit inclusion set, and exact entry map;
- rejection of validation assets lacking frozen entry months;
- training labels fully realized before episode start;
- terminal boundary exclusion so episode rewards are strictly complete before the next monthly decision;
- causal z-score combination semantics and the two-finite-component requirement;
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
- the frozen adaptive/combination decision taxonomy.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation root commitment has been published yet.
- No official validation has run.
- No validation-cohort prediction outcome has been computed or inspected.
- This implementation does not authorize paper trading or live trading.
