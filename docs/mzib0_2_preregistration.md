# MZIB-0.2 final scientific preregistration

**Version:** `MZIB02-SCIENCE-v1.2`  
**Date:** 2026-12-20  
**Revision note:** v1.1 corrects the pinned NumPy version from 1.26.4 to the measured implementation version 2.2.6. v1.2 is a narrow operational-accounting clarification recorded before validation: required non-inferential deterministic integrity fixtures may use at most 560 additional logical synthetic evaluations outside the 11,520 development-grid interaction count. No estimand, arm, margin, endpoint or decision rule is changed.  
**Status:** scientific protocol for controlled implementation and development integrity testing. **Official validation is not authorized by this document.**

This experiment is research-only synthetic benchmark infrastructure. It is not market alpha, not financial advice, and not evidence of trading profitability. It cannot establish cross-episode research-policy learning.

## 1. Historical preservation

MZIB-0 remains **FAIL** under its historical rules. MZIB-0.1 remains **PASS** under its historical rules. Neither historical artifact nor acceptance criterion is modified by this protocol.

The implementation reference for unchanged mathematical primitives is commit `ffeb2262469eedad21b129237aed04cb4e9ac078`, with only the explicitly listed MZIB-0.2 differences permitted, especially the evaluator-controlled random-stream refactor.

## 2. Scientific objective

Estimate whether the outcome-dependent committee term in the current Hybrid acquisition rule improves final predictive performance beyond geometry-only experimental design, and then whether coupling acquisition to target-episode outcomes adds value beyond an independent same-family adaptive control.

This is a narrow within-episode mechanism audit. It does not test universal feedback value, open-ended law discovery, learned improvement across episodes, or financial performance.

## 3. Arms

Exactly four target arms:

1. `fixed_diversity` (`F`)
2. `geometry_only` (`G`)
3. `hybrid_original` (`H`)
4. `ghost_replay` (`R`)

Ghost Replay uses one fresh independent donor world per target world, including null targets. Donor interactions are evaluator controls, not deployable free data.

No additional confirmatory arm is allowed. Permuted feedback is not part of this experiment.

## 4. Frozen environment

- Input dimension: 4.
- Query budget: 48 target interactions per target arm.
- Non-null families: `additive_sparse`, `interaction_only`, `regime_switch`.
- Null family: `null`.
- Each block contains exactly one target world from each family.
- 144 validation blocks and 12 disjoint development blocks.
- Validation blocks are phase 2 blocks 0–143.
- Development blocks are phase 1 blocks 0–11.
- Validation count: 512 validation inputs per target world.
- Ridge penalty: 0.05 for every non-intercept basis coefficient; intercept unpenalized.
- Candidate count: 256.
- Committee size: 5.
- Warm-start/coverage prefix: first 12 queries.
- Practical superiority margin: `δ = 0.005` absolute final noisy normalized-RMSE units.
- No optional sample-size extension.

The world generator, basis library, noise distributions, family proportions, estimator, validation count, acquisition formulas, claim threshold and target threshold follow the historical MZIB mathematical definitions, except for evaluator-controlled stream separation specified here.

## 5. Exact stream manifest

### 5.1 PRNG and seed derivation

All streams use Python 3.10.12 and NumPy 2.2.6 `numpy.random.Generator(PCG64(seed))` unless explicitly stated otherwise. Exact null upper bounds use SciPy 1.15.3.

A stream seed is derived as follows:

```text
material = "mzib02-stream-v1|" + root + "|" + phase + "|" + block + "|" + family_index + "|" + role + "|" + stream + "|" + query_index
seed = little-endian unsigned uint64 formed from the first 8 bytes of SHA256(UTF-8(material))
```

All numeric fields are decimal integers with no padding. `query_index` is `0` for non-query streams.

Family indices:

```text
additive_sparse=0
interaction_only=1
regime_switch=2
null=3
```

Phase IDs:

```text
development=1
validation=2
```

Role IDs:

```text
target=1
donor=2
design=3
validation=4
analysis=5
```

Stream IDs:

```text
world_latent=1
target_query_noise=2
donor_query_noise=3
fixed_design=4
validation_inputs=5
validation_noise=6
candidate_pool=7
committee_indices=8
```

The public development root is exactly:

```text
mzib02-development-root-v1
```

The validation root does not exist in this scientific freeze and must not be inferred. Before any validation, an independent executable seal must commit to a private 256-bit validation root by publishing only `SHA256(validation_root_hex)`. No selector may receive the root, stream material or seed-derivation ability.

No stream may depend on process scheduling, wall-clock time, Python object identity, another arm's draw count, or execution order.

### 5.2 World latent streams

For each `(phase, block, family)`:

- target world latent stream: role `target`, stream `world_latent`;
- donor world latent stream: role `donor`, stream `world_latent`.

The resulting seed is passed to the historical `make_world(family, seed)` procedure. Donor coefficients, donor noise scale and donor latent state are independent of the target conditional on family.

### 5.3 Query noise streams

For each target world, one target stream produces exactly 48 standard-normal draws in query order:

```python
noise = np.random.default_rng(seed).normal(0.0, 1.0, 48)
```

The same target noise sequence is used by all four target arms, indexed by query number. Noise is exogenous and does not depend on coordinates.

Each donor has an independent donor noise stream producing 48 standard-normal draws for donor selection only. Donor noise never enters the target replay estimator.

### 5.4 Fixed-design stream

For each `(phase, block, family)`, the fixed sequence is generated once with role `design`, stream `fixed_design` using exactly the historical fixed-diversity construction:

1. generate a pool of shape `(2048,4)` with independent uniform `[-1,1)` coordinates;
2. choose the first selected index as `pool_rng.integers(2048)`;
3. repeatedly choose the pool row maximizing the minimum Euclidean distance to already selected rows;
4. already-selected rows receive distance `-1.0` before `argmax`;
5. `numpy.argmax` resolves ties by first index;
6. retain the first 48 selected rows in order.

The first 12 rows are the shared prefix for Geometry, Hybrid and Ghost/donor. Fixed uses all 48 rows.

### 5.5 Candidate streams

For each target-cell `(phase, block, family)` and each zero-based query index `q=12..47`, one evaluator stream with role `design`, stream `candidate_pool` generates shape `(256,4)` uniform `[-1,1)` candidates in row-major NumPy order.

The identical candidate matrix is supplied to Geometry, target Hybrid and the donor Hybrid selector at the same query index. Target Ghost Replay does not select, but its donor selection uses the same matrix.

### 5.6 Committee bootstrap streams

For each target-cell and zero-based query index `q=12..47`, with history length `n=q`, one evaluator stream with role `design`, stream `committee_indices` generates:

```python
indices = rng.integers(0, n, size=(5, n), dtype=np.int64)
```

Row `j` is the bootstrap index vector for committee member `j`. The same matrix is supplied to target Hybrid and donor Hybrid. Geometry never consumes committee streams. This evaluator-controlled construction is an intended RNG refactor of the historically equivalent bootstrap distribution.

### 5.7 Validation streams

For each target world, validation inputs are generated from role `validation`, stream `validation_inputs`:

```python
x_validation = rng.uniform(-1.0, 1.0, (512,4))
```

Validation noise is generated independently from role `validation`, stream `validation_noise`:

```python
validation_noise = rng.normal(0.0, 1.0, 512)
```

The same target validation inputs and noise are used for all four target arms. Validation information is evaluator-only and is never supplied to any selector.

## 6. Exact acquisition and estimation rules

### 6.1 Shared mathematical operations

The basis is the historical 35-term basis. Ridge fitting, RMSE, normalized RMSE and cross-validated confidence follow the historical implementation exactly, except evaluator-controlled streams replace internal agent seeds.

The final estimator in every target arm trains only on true target `(x,y)` pairs collected by that arm. It never trains on donor outcomes.

The claim rule is exactly:

```text
claimed_law = cross_validated_confidence >= 0.60
```

Cross-validated confidence uses the historical deterministic 4-fold construction.

### 6.2 Fixed Diversity

At query `q`, select row `q` of the fixed sequence. It uses no outcomes and no adaptive geometry.

### 6.3 Geometry Only

For queries `q<12`, select fixed prefix row `q`.

For queries `q=12..47`:

1. form the historical basis matrix of the observed target x coordinates;
2. form the ridge precision matrix with intercept unpenalized;
3. compute historical posterior variance for each candidate;
4. z-score the posterior-variance vector using population standard deviation;
5. select the first `argmax` of that score.

Geometry receives x coordinates only. It must not receive outcomes, donor information, validation information or hidden parameters.

### 6.4 Hybrid Original

For queries `q<12`, select fixed prefix row `q`.

For queries `q=12..47`:

1. compute the same z-scored posterior variance as Geometry;
2. for each of 5 committee rows, fit the historical ridge estimator to the bootstrap-resampled observed `(x,y)` pairs;
3. predict all candidates with each committee model;
4. compute population variance across committee predictions at each candidate;
5. z-score committee variance;
6. add z-scored posterior variance and z-scored committee variance;
7. select the first `argmax`.

Target Hybrid uses target outcomes. Donor Hybrid uses donor outcomes. Hybrid never receives validation information or hidden coefficients.

### 6.5 Independent-World Replay / Ghost

For each target cell, first run donor Hybrid in its independent donor world using the shared prefix, candidate pools, committee indices and tie-breaking rules. Donor Hybrid receives only donor outcomes.

After the donor path is complete, replay exactly those 48 coordinates in the target world. Target responses at those coordinates are used only by the replay arm's final estimator. Target responses never influence donor or replay selection.

The donor path must be committed before target responses are read into the replay evaluator.

## 7. Endpoints

### 7.1 Primary endpoint

Final target noisy validation normalized RMSE at query budget 48.

### 7.2 Secondary endpoints

- noiseless normalized signal recovery where signal variance is positive;
- unnormalized noiseless null error, because null signal variance is zero;
- mean post-warmup error at queries 13–48;
- final-error contrasts defined below;
- null claim counts and exact binomial upper bounds;
- acquisition compute time;
- first-hit diagnostics only. First hit is never realized sample savings.

## 8. Exact confirmatory analysis

Let `G,H,R,F` denote final target noisy NRMSE at query 48 for Geometry, Hybrid, Ghost Replay and Fixed.

For every target cell, form paired differences within the same target. Within each block, average equally across exactly the three signal families. Never include nulls, donor scores or query steps as independent replicates. Then average the 144 block values equally.

### 8.1 Primary Committee Efficacy

```text
A = G − H
```

- PASS if lower confidence bound `L > 0.005`.
- FAIL against the practical target if upper confidence bound `U < 0.005`.
- Otherwise INCONCLUSIVE, including equality.
- FAIL does not imply zero effect, harm or equivalence.

### 8.2 Secondary Episode-Specific Feedback Value

```text
B = R − H
```

This test is confirmatory only if A passes. Positive attribution if `L > 0`; evidence in the opposite direction if `U < 0`; otherwise INCONCLUSIVE.

If A does not pass, report B descriptively with label `NOT_TESTED_CONFIRMATORILY`, not FAIL. The ordered positive tests use the lower end of central 95% intervals, nominal one-sided 2.5% per step. The opposite-direction result is not another opportunity for success.

### 8.3 Exploratory arithmetic decomposition

```text
C = G − R
A = B + C
```

Report C and the identity as an arithmetic check on the same paired data. This is not a pure causal decomposition. Never add interval endpoints to infer an interval and never divide B by A to claim a percentage of intelligence caused by feedback.

### 8.4 Adoption gate

A research shortlist recommendation for Hybrid requires all of the following:

1. A passes;
2. B is positive;
3. lower 95% bound for `F − H` is positive;
4. one-sided exact 95% upper bound for Hybrid null-claim probability is at most 10%;
5. integrity and deterministic replay checks pass.

Under 144 IID null target episodes, at most 8 observed claims satisfies that bound. This is a per-null claim probability, not general discovery FDR.

No production or cost-effectiveness promotion is licensed: `COST_DECISION_DEFERRED`. Safety or adoption failure does not rewrite A or B.

## 9. Exact bootstrap analysis procedure

Sort validation blocks by committed block index. Use Python 3.10.12 and NumPy 2.2.6:

```python
rng = np.random.Generator(np.random.PCG64(2026122002))
bootstrap_indices = rng.integers(0, 144, size=(20000, 144), dtype=np.int64)
```

Apply this same matrix to every contrast. Use float64 arrays. Compute percentile quantiles `0.025` and `0.975` with `method="linear"`. Compare unrounded bounds.

Report the SHA256 digest of `bootstrap_indices.tobytes()` together with estimates, intervals, decision labels and family summaries. There is one final look. The analysis RNG is distinct from experimental committee bootstrap resampling.

## 10. Evidence schema

The evidence bundle is JSON Lines encoded UTF-8. No artifact may be overwritten, deleted or truncated.

Required record types:

1. `metadata`: protocol version, source revision, environment, preregistration hash, root commitments, stream-manifest hash, research-only flags and timestamps.
2. `episode`: phase, block, family, arm/role, stream commitments, final metrics, claim fields, timing fields and evidence digests.
3. `step`: phase, block, family, arm/role, query index, selected coordinate, observed outcome, exogenous noise draw, selection source, selected candidate index where applicable, candidate digest, committee-index digest, selector-input digest and timing.
4. `donor_commitment`: donor stream commitments and donor coordinate-path digest before target replay outcomes are read.
5. `validation_reference`: target validation input/noise digests and validation-count metadata.
6. `integrity`: deterministic replay, Cartesian-grid and malformed-evidence check results.

Large arrays that are deterministic functions of immutable streams may be reconstructed rather than stored, but their digests and exact reconstruction rules must be stored. Actual target/donor coordinates and outcomes must be retained.

## 11. Resource accounting and limits

One auditable evidence-size rule: the complete validation evidence bundle, including sidecars, must be at most **100 MiB = 104,857,600 bytes** after lossless gzip compression using Python `gzip.compress(data, compresslevel=9, mtime=0)`. Raw byte size must also be recorded. No evidence may be deleted to meet the cap.

Expected validation interaction count:

```text
target episodes = 144 × 4 × 4 = 2304
target queries = 2304 × 48 = 110592
donor episodes = 144 × 4 = 576
donor queries = 576 × 48 = 27648
validation environment queries = 138240
```

Development experimental-grid interactions add at most:

```text
target episodes = 12 × 4 × 4 = 192
donor episodes = 12 × 4 = 48
development grid queries = 11520
```

Required deterministic integrity fixtures are non-inferential correctness probes, not experimental episodes. With the frozen fixture shape (`budget=16`, seven fixture cells), they may add at most 560 logical synthetic evaluations. They must not be used for efficacy analysis or tuning, must be disclosed separately, and must count toward wall-clock, memory and implementation resource measurements. Total logical evaluations in the complete development runner are therefore at most 12,080.

Operational limits:

- CPU-only; no GPU required.
- Development wall clock: 30 minutes.
- Validation wall clock: 3 hours.
- Memory: 8 GiB across the entire process tree.
- Timer start: immediately before the first environment query for the phase.
- Timer end: after final evidence serialization closes.
- A feasibility failure blocks validation and is labeled `INVALID_RESOURCE`, never a scientific FAIL.
- Any operational amendment must be recorded before validation; no silent relaxation.

## 12. Required development-only integrity invariants

These tests are correctness fixtures, not efficacy tests. They must not tune hyperparameters, margins or methods.

1. **Target Intervention:** holding donor/design streams fixed and replacing target responses must not alter Fixed, Geometry or Ghost coordinates. Hybrid is allowed, but not required, to change.
2. **Donor Intervention:** changing only donor information must not alter Fixed, Geometry or target Hybrid trajectories. Ghost target coordinates must match the corresponding donor path exactly.
3. **Identical Twin:** in an isolated fixture with identical donor/target world parameters, noise and design streams, Hybrid and Ghost must select identical coordinates and produce identical target predictions under the frozen numerical tolerance.
4. Shared Prefix.
5. Candidate Pool Identity.
6. Committee Bootstrap Stream Identity.
7. Arm Execution Order Invariance.
8. Validation Information Isolation: changing validation streams must not alter acquisition coordinates.
9. Complete Cartesian Grid Enforcement.
10. Missing, duplicate and malformed evidence rejection.
11. Deterministic Replay.
12. Resource feasibility and evidence-size projection.

## 13. Invalidation rules

The run is `INVALID`, not FAIL, if any of the following occurs:

- missing, duplicated or malformed grid cells;
- selector access to validation, hidden coefficients, family labels, seeds or donor target information outside its authorized boundary;
- candidate/bootstrap/tie stream mismatch;
- query-budget mismatch;
- immutable artifact overwrite, deletion or truncation;
- failure of deterministic replay;
- donor reuse across target cells;
- evidence cap violation or undocumented operational amendment.

## 14. Signed scientific decision boundary

This document fixes the scientific protocol only. It does not seal the executable revision, environment, private validation root commitment or development integrity results. Official validation requires a separate authorization and a separate executable seal after independent implementation audit.
