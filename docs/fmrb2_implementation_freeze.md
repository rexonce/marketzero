# FMRB-2 Implementation Freeze

Date: 2026-12-21  
Protocol: `FMRB2-CAX-POWER-v1.1`

## Freeze status

The FMRB-2 implementation, canonical dataset manifest, development-only integrity evidence, and test suite are frozen for review before validation-root generation. **No validation-cohort outcome matrix has been computed.** The only matrix exercises performed used already-public development assets for mechanical integrity/resource testing.

This freeze includes pre-outcome corrections from design review: initial liquidity eligibility is measured on the regular causal grid with zero-volume bars included, and initial volatility uses only adjacent valid closes so returns across missing bars are not mislabeled as one-bar volatility. These corrections did not change the resulting 80-asset cohort and did not alter the action menu, causal estimands, margin, contrast hierarchy, or decision rules.

Implementation review produced additional pre-outcome integrity corrections: placebo scaling now uses original unpermuted development contexts so validation contexts cannot move the coordinate system; official validation requires the published root commitment before touching data or outputs; the bootstrap replicate count is no longer operator-overridable; canonical CSV bytes are LF-explicit across operating systems; and dataset rebuilds are serialized by an atomic build lock, audit the full frozen cohort before writing, and refuse to overwrite existing canonical evidence by default. These are implementation-integrity corrections only, not changes to the scientific estimands or decision rules.

A separate pre-outcome statistical audit of the already-burned FMRB-1 archive showed that one-dimensional asset/month bootstrap envelopes can understate joint asset/time dependence. Protocol v1.1 therefore adds a joint asset-by-month-block bootstrap to the conservative envelope before any validation root or FMRB-2 outcome existed. This makes acceptance harder and more conservative; it does not alter the controller, feedback, estimands, contrasts, margin, cohort, or decision hierarchy. The preregistration also explicitly scopes the resampler as a conservative dependence-sensitivity envelope rather than exact finite-sample inference, because adaptive policy trajectories are not re-simulated and arbitrarily persistent common shocks remain an econometric limitation.

## Frozen implementation hashes at authoring time

- `marketzero/fmrb2.py`: `4ecc6b976c51fe7cacefb921f1b8927ec1b321aad62d468580f6753947bb7f01`
- `scripts/run_fmrb2_validation.py`: `ffa83c38afb6119075afd145fc3ab18130c9205c6e4ac305b76dbb1965ff0361`
- `scripts/build_fmrb2_dataset.py`: `6dd7b73e562d47c7ca50704cbd052351c06fcf2b6e636ed7c1c59b25862b3174`
- `scripts/run_fmrb2_development.py`: `1da9833e144d81d319d547d7a8b25256a9779a82aebdffc920b0c6e6e37e9726`
- `tests/test_fmrb2.py`: `606841f4ce048e8de8664b51bf662476cc2d9de2fe197ccdd40ffc31c203149d`
- `docs/fmrb2_preregistration.md`: `11bde9465d1db28c103941cc4e9086bc761a34ad8785575ead1db30292cc551d`
- `data/fmrb2_data_manifest.json`: `deb1039b2f75e9f357ede2c73e628be2452e4fec7d57af730663d60836c7de81`
- development integrity JSON: `82b27ace51e3695a00bbe9e2b85a878d8b5d0cb519666aa076677ab005943fb9`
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
- exact bootstrap-evaluation replay equality: `true`
- evaluation digest: `9082f1ca3ef3852f6d5ad5f56613d03cb90fccf12dd38089b32332a67a4920f8`
- outcome digest: `4475810c5a7738d0ac7054978b26051bf1ac426a6da45935173776e5563bc1de`
- policy digest: `28bd4e305e0907367d7e6a3249f9f0ca324f25172b388e6b62eba74680507966`
- elapsed: 12.06 seconds with 8 worker processes
- rough per-asset compute projection in the artifact: 196.93 seconds at the same parallelism

The projection is a mechanical scaling estimate from the small development fixture, not a guarantee of official runtime; validation policy simulation has a larger validation-asset cross-section. It is used only as a feasibility screen against the multi-hour resource budget.

## Test verification

Full repository test command:

```bash
PYTHONPATH=. python -m pytest tests -q
```

Result: exit code 0; 998 tests collected and passed.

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
- exact joint asset-by-month-block bootstrap duplication in both dimensions;
- development-only context scaler anchoring;
- causal summed reference-market return construction;
- placebo residual consistency inside the permuted-context world;
- placebo scaler anchoring to original unpermuted development memory;
- published-root commitment verification before official validation;
- build-lock serialization plus refusal to overwrite canonical dataset evidence before cache or output writes;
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
