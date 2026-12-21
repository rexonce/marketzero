# FMRB-2 Implementation Freeze

Date: 2026-12-21  
Protocol: `FMRB2-CAX-POWER-v1.0`

## Freeze status

The FMRB-2 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

This freeze includes pre-outcome corrections from design review: initial liquidity eligibility is measured on the regular causal grid with zero-volume bars included, and initial volatility uses only adjacent valid closes so returns across missing bars are not mislabeled as one-bar volatility. These corrections did not change the resulting 80-asset cohort and did not alter the action menu, causal estimands, margin, contrast hierarchy, or decision rules.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb2.py`: `a4a37815e6b2744bf8f32b73d8a634cdd1d0230614f993923f1f816e1ea70a66`
- `scripts/run_fmrb2_validation.py`: `5f9748a13750b6780b0f41ac25d4b958bc333814a36f9622433efa3027bd5c49`
- `scripts/build_fmrb2_dataset.py`: `b446a89e947f5c67663b57041f2e70e6eabf3e793169b099322c7925bddb062d`
- `tests/test_fmrb2.py`: `470dc29319c8757062a545bb15dcede2724647ed563faea05a3635edf169dffc`
- `docs/fmrb2_preregistration.md`: `d921366d2b6f52fd4ece8c4e8b3f58ef00faed4704b3c6d7bb3ae672a205e04b`
- `data/fmrb2_data_manifest.json`: `475a64b9b71be7fb80ec948354f7c5e31ea060d9cff9a01359990f39f4a7f398`
- development integrity JSON: `796bda31ea194e3c1df51e2e119031f7142b2b2c0490763bb2b98a6fe5279f9d`
- candidate universe audit CSV: `147bb5b9b8b8ad34893061213173e9fc579abbe247e1cf818fba0db7827e2432`

The implementation freeze commit hash is the authoritative chained reference for these files.

## Canonical dataset

- Development assets: 18/18 present, with pre-2022 training history preserved.
- Newly blinded validation candidates audited: 117.
- Included validation assets: exactly the frozen 80-asset cohort.
- Excluded before outcomes by deterministic measurement rules: 37 total (6 quality failures, 29 liquidity failures, and 2 volatility failures; one quality failure failed both gap and episode-coverage rules).
- Original FMRB-1 validation candidates: zero overlap with the FMRB-2 validation cohort.

No exclusion used prediction performance or outcome information. Per-file SHA-256 hashes are in `data/fmrb2_data_manifest.json` and verified by `scripts/run_fmrb2_validation.py` before any official run. Raw files retain Binance open-time stamps; the benchmark panel and quality audit interpret them as completed-bar close time by shifting exactly one 4h bar.

## Development-only integrity evidence

Mechanical development test used BTC/ETH/SOL/XRP as ordinary development programs and NEO/AAVE only as pseudo-validation programs to exercise interfaces. These are public development assets; the result is not validation evidence and was not used for tuning. The exact JSON is committed at `artifacts/fmrb2_development_integrity.json` despite the generic artifact ignore rule because it is development-only integrity evidence, not a validation outcome.

- outcome rows: 2,124
- policy rows: 560
- nonnull reward fraction: 1.0
- exact replay equality: `true`
- outcome digest: `4475810c5a7738d0ac7054978b26051bf1ac426a6da45935173776e5563bc1de`
- policy digest: `28bd4e305e0907367d7e6a3249f9f0ca324f25172b388e6b62eba74680507966`
- elapsed: 10.31 seconds with 8 worker processes
- rough per-asset compute projection in the artifact: 168.46 seconds at the same parallelism

The projection is a mechanical scaling estimate from the small development fixture, not a guarantee of official runtime; validation policy simulation has a larger validation-asset cross-section. It is used only as a feasibility screen against the multi-hour resource budget.

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 994 tests collected and passed.

Targeted FMRB-2 tests cover:

- exact preservation of FMRB-1 core mechanism constants;
- the frozen 80-asset cohort and exclusion of quarantined FMRB-1 assets;
- training labels fully realized before episode start;
- terminal boundary exclusion so episode rewards are strictly complete before the next monthly decision;
- close-time conversion of Binance open-time rows;
- exclusion of validation-asset pre-coverage experiment outcomes from controller memory;
- deterministic policy replay under one root;
- contextual-ridge small-sample fallback;
- repeated-block month bootstrap semantics, including the final partial 35-month block;
- development-only context scaler anchoring;
- causal summed reference-market return construction;
- placebo residual consistency inside the permuted-context world;
- preservation of missing bars rather than zero/flat-price imputation;
- exact sparse-observation fallback in `within_recent6`;
- deterministic per-episode oracle selection reporting;
- the frozen `FAIL-HARM`/`FAIL-PRACTICAL`/`INCONCLUSIVE` decision taxonomy.

## Explicit non-events and non-claims

- No private validation root exists yet.
- No validation root commitment has been published yet.
- No official validation has run.
- No validation-cohort prediction outcome has been computed or inspected.
- This implementation does not authorize paper trading or live trading.
