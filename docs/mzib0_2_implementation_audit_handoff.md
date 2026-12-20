# MZIB-0.2 Implementation and Development Audit Handoff

**Status:** scientific freeze and controlled implementation complete; development-only integrity testing complete. **Official validation has not been run.** No validation root was generated, no validation seed material was accessed, no validation outcomes were inspected, and MZIB-1 implementation has not begun.

## 1. Exact scope

Authorized scope was limited to:

1. final scientific preregistration;
2. controlled local implementation of the four-arm feedback ablation;
3. development-only integrity and resource testing;
4. immutable audit handoff.

Explicitly outside scope:

- official validation execution;
- validation-world generation, access, inspection, unblinding, or scoring;
- efficacy analysis of development outcomes;
- hyperparameter, threshold, estimator, acquisition, or analysis optimization using development outcomes;
- MZIB-1 implementation;
- modification of historical MZIB-0 or MZIB-0.1 artifacts or acceptance criteria.

## 2. Exact implementation revision

Worktree: `/home/ubuntu/repos/marketzero-mzib02`  
Branch: `devin/1797782000-mzib02-feedback-ablation`  
Base: `origin/main` at `83b717b` when the worktree was created.

Commit chain:

1. `5f9f020` — Freeze MZIB-0.2 scientific protocol
2. `db431b3` — Implement controlled MZIB-0.2 feedback ablation
3. `2ab67e3` — Correct MZIB-0.2 environment and integrity checks
4. `8e02573` — Strengthen MZIB-0.2 evidence rejection tests

The final sealed development evidence was generated with runtime-relevant implementation revision:

`8e0257366a4aa7fc103bd1f3a23f631aaa409126`

The branch had not been pushed and no pull request existed at the time this handoff was written.

## 3. Frozen protocol revision

Protocol version: `MZIB02-SCIENCE-v1.1`  
Preregistration file: `docs/mzib0_2_preregistration.md`  
Preregistration SHA256:

`bd9a15677d7367c0e0ceeb61489adbf0b9f503af9edb0f21e7e7708f6a033c27`

Revision note: v1.1 corrected the pinned NumPy version from `1.26.4` to measured `2.2.6`. No estimand, arm, margin, endpoint, or decision rule changed.

## 4. Controlled design implemented

Implemented arms:

1. `fixed_diversity`
2. `geometry_only`
3. `hybrid_original`
4. `ghost_replay`

Experimental grid:

- 144 validation blocks planned;
- 12 disjoint development blocks used here;
- families: `additive_sparse`, `interaction_only`, `regime_switch`, `null`;
- query budget 48;
- warm prefix 12;
- candidate count 256;
- committee size 5;
- validation count 512;
- practical margin `δ = 0.005`.

The implementation always generates the donor Hybrid path first, commits it before target-arm execution, and replays those coordinates in the target Ghost arm. Target query noise is shared across target arms by query index; donor noise is independently streamed. The target Ghost arm uses target outcomes only for final estimation, not for selecting its query path.

## 5. Random-stream and information-boundary specification

Every stream seed is derived exactly as specified in the preregistration:

```text
material = "mzib02-stream-v1|" + root + "|" + phase + "|" + block + "|" + family_index + "|" + role + "|" + stream + "|" + query_index
seed = little-endian unsigned uint64 formed from first 8 bytes of SHA256(UTF-8(material))
```

IDs are fixed in the preregistration: family indices `0..3`, phases `development=1`, `validation=2`; roles `target=1`, `donor=2`, `design=3`, `validation=4`, `analysis=5`; streams `world_latent=1`, `target_query_noise=2`, `donor_query_noise=3`, `fixed_design=4`, `validation_inputs=5`, `validation_noise=6`, `candidate_pool=7`, `committee_indices=8`.

Development root used here: `mzib02-development-root-v1`.

Candidate pools and committee bootstrap indices are evaluator-generated deterministic public-control streams. Validation inputs/noise are evaluator-private streams and are not exposed to acquisition selectors. All arms receive identical candidate pools, committee streams, target query noise, validation inputs, and validation noise for a cell.

## 6. Files and hashes

| File | SHA256 |
|---|---|
| `docs/mzib0_2_preregistration.md` | `bd9a15677d7367c0e0ceeb61489adbf0b9f503af9edb0f21e7e7708f6a033c27` |
| `marketzero/mzib02.py` | `af1ce6f6eef9cd556e3578e1199db0145dcc95b57a2be128c2a37ce730aa1ce4` |
| `scripts/check_mzib02_development.py` | `de788079a479c1fafdeb95a78390cb350cbe986688f4c8f081cc511f8f250dd8` |
| `scripts/run_mzib02_validation.py` | `a2fb591d8c549d31d4175e04b6744aae4103ecd6b0bacf3ac21c8e18253fe21d` |
| `tests/test_mzib02.py` | `94de0b8ddc52d113e5348a7f185d6cd9ff5ae9fc07eb32462f4fd66d022730b5` |
| development evidence gzip | `9694e1ef70a703df5afa48edf9b05fca97b1baa9567ec5765dc44ec25d87adb4` |
| development integrity report | `72a04b47f6425f0293bc2ca87f35abdd2013a650039dea4de85355c20fe7e72b` |

Implementation diff from `origin/main` before adding artifacts/this handoff: five files, 1,796 inserted lines:

- `docs/mzib0_2_preregistration.md`
- `marketzero/mzib02.py`
- `scripts/check_mzib02_development.py`
- `scripts/run_mzib02_validation.py`
- `tests/test_mzib02.py`

Historical MZIB-0/0.1 artifacts and acceptance criteria were not modified.

## 7. Test results

Targeted MZIB-0.2 tests:

```text
pytest -q tests/test_mzib02.py
12 passed
```

These tests cover shared prefix, Ghost/donor coordinate equality, candidate identity, committee-stream identity, target intervention, donor intervention, identical-twin behavior, validation isolation, execution-order invariance, deterministic replay excluding timing fields, Cartesian grid rejection, malformed/duplicate evidence rejection, analysis decisions and arithmetic identity, and append-only gzip evidence writing.

Full repository suite at the final revision:

```text
pytest -q tests --disable-warnings
948 passed, exit code 0
```

## 8. Development evidence bundle

Final development evidence:

`results/mzib02_development/mzib02_sealed_dev_8e02573_evidence.jsonl.gz`

Report:

`results/mzib02_development/mzib02_sealed_dev_8e02573_integrity_report.json`

Evidence integrity:

- gzip SHA256: `9694e1ef70a703df5afa48edf9b05fca97b1baa9567ec5765dc44ec25d87adb4`
- compressed bytes: `2,707,544`
- raw bytes before compression: `9,436,726`
- raw SHA256: `0abcb2e9b16ecfae04b7c62ff32dcdab7f45a37c4e0450062b599d3eb206cee8`

Record counts:

- 1 metadata record;
- 48 donor commitments;
- 48 validation references;
- 240 episode records;
- 11,520 step records.

The 240 episodes are 48 fixed, 48 geometry, 48 target hybrid, 48 target ghost, and 48 donor episodes. Donor steps are labeled `ghost_replay` because the donor trajectory is the committed replay source. No efficacy analysis was performed on these development outcomes.

## 9. Development integrity results

The sealed development report has `all_integrity_checks_pass = true`.

All of the following checks passed:

- shared prefix;
- Ghost exactly matches committed donor coordinates;
- candidate-pool identity;
- committee-stream identity;
- target intervention boundary;
- donor intervention replays changed donor;
- identical-twin coordinates;
- identical-twin score;
- validation-information isolation;
- arm execution-order invariance;
- deterministic replay after excluding timing fields;
- complete Cartesian fixture accepted;
- missing grid rejected;
- duplicate grid rejected;
- malformed evidence rejected;
- duplicate evidence rejected;
- valid evidence schema accepted.

Deterministic replay strips only runtime timing fields (`selector_time_seconds`, `evaluation_time_seconds`, `acquisition_time_seconds`) before digest comparison. Scientific records, outcomes, seeds, coordinates, digests, and model outputs are not stripped.

## 10. Resource measurements and validation projection

Measured final development run:

- wall time: `56.028765425999154` seconds;
- maximum RSS, current process: approximately `62.16 MiB`;
- CPU count: 8;
- platform: Linux x86_64;
- Python `3.10.12`;
- NumPy `2.2.6`;
- SciPy `1.15.3`.

Linear projection from 12 development blocks to 144 validation blocks:

- projected validation wall time: approximately `672.35` seconds;
- hard validation wall cap: `10,800` seconds;
- projected compressed evidence: approximately `32,490,528` bytes;
- hard compressed evidence cap: `104,857,600` bytes;
- hard memory cap: `8,589,934,592` bytes.

Memory is measured for the current process. The present implementation is single-process; if multiprocessing or worker trees are introduced later, process-tree memory accounting must be added and rerun before validation.

## 11. Validation-runner controls already implemented but not executed

`scripts/run_mzib02_validation.py` exists but was not run. It requires all of the following:

- `--validation-root-file` outside the repository;
- `--validation-root-commitment` matching the root file SHA256;
- `--validation-authorization-token OFFICIAL_VALIDATION_AUTHORIZED`;
- wall-time cap enforcement;
- memory cap enforcement;
- compressed evidence cap enforcement.

No validation root file was generated. No validation commitment was produced. No official validation authorization token was supplied or used.

## 12. Reproduction instructions

From a clean checkout of the final branch:

```bash
python -m pytest -q tests/test_mzib02.py
python -m pytest -q tests
python scripts/check_mzib02_development.py \
  --blocks 12 \
  --budget 48 \
  --validation-count 512 \
  --label audit_reproduction
```

Expected development behavior at the audited revision:

- all integrity checks true;
- no efficacy analysis printed or computed;
- evidence and report written under `results/mzib02_development/`;
- wall time roughly one minute on the audited machine;
- evidence compressed size around 2.6–2.8 MiB.

Do not run `scripts/run_mzib02_validation.py` until a separate explicit official-validation authorization, validation root commitment procedure, and independent audit approval exist.

## 13. Known limitations and risks

1. Percentile-bootstrap operating characteristics are not measured; normal power planning was only a design approximation.
2. `N=144` is a screening budget, not adequate to detect every effect barely above `δ=0.005`.
3. Independent-World Replay isolates episode-specific target coupling within a matched family/noise context; it does not prove feedback is universally useful or useless.
4. The primary endpoint is noisy validation NRMSE, so it is an economic/evidential performance measure rather than pure noiseless law recovery.
5. The benchmark remains within-episode adaptation; it does not test cross-episode research-policy learning.
6. The world grammar is still a fixed known basis library; it does not test open-ended discovery of new scientific questions.
7. Noise-scale separation between signal and null families remains a possible distributional shortcut in the inherited grammar.
8. Null count remains finite; zero observed false claims cannot prove a very low false-claim rate.
9. Memory measurement is current-process only, though the audited implementation is single-process.
10. Linear wall/evidence projections are feasibility estimates, not guaranteed validation-runtime bounds.
11. Development evidence contains outcomes by necessity, but those outcomes were not analyzed and must not be used for tuning.
12. The executable validation seal is incomplete because no validation root has yet been generated and committed under the separate official-validation procedure.

## 14. Decision boundary for the next phase

The next scientifically valid step is independent audit of this implementation and handoff. Official validation may proceed only after explicit authorization that includes the validation-root generation/commitment ceremony. If implementation changes are required, the scientific protocol must be re-frozen or explicitly amendment-versioned before validation.
