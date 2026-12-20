# MZIB-0.2 Implementation and Development Audit Handoff

**Status:** scientific freeze and controlled implementation complete; development-only integrity testing complete. **Official validation has not been run.** No validation root was generated, no validation seed material was accessed, no validation outcomes were inspected, and MZIB-1 implementation has not begun.

This handoff supersedes the first archived v1.1 development bundle. The v1.1 artifact remains immutable in git history and in `results/mzib02_development/`; it is not the final candidate for validation.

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

Worktree used for implementation: `/home/ubuntu/repos/marketzero-mzib02`  
Original branch: `devin/1797782000-mzib02-feedback-ablation`  
Review-hardening branch: `devin/1797791000-mzib02-review-hardening`  
Runtime-relevant implementation commit used for the final sealed development run:

`0a0f26bb91f4833986db93998ae9dbac83ab15ef`

Later archive commits add only this handoff and sealed development artifacts; they do not change runtime source files. Scientific source identity is therefore defined primarily by the source-file digests below, not only by the final git commit ordinal.

Relevant implementation commits after the original archive commit:

1. `bc3d1bd` — Correct null noiseless normalization
2. `b741e66` — Support NumPy 1.26 replay copies
3. `a6d8b30` — Add MZIB-0.2 scientific provenance digests
4. `7a43f04` — Gate validation on certified replay integrity
5. `9ec494e` — Measure development resources after evidence serialization
6. `baf6eba` — Enforce validation caps through serialization
7. `3be2d89` — Clarify development fixture query accounting
8. `0a0f26b` — Pin validation integrity by source-file digests

## 3. Frozen protocol revision

Protocol version: `MZIB02-SCIENCE-v1.2`  
Preregistration file: `docs/mzib0_2_preregistration.md`  
Preregistration SHA256:

`566b03e1d8281845893adb7700daeff0c0db61a2ac498adadc4317bb2a7adfef`

Revision history:

- v1.1 corrected the pinned NumPy version from `1.26.4` to measured `2.2.6`.
- v1.2 is a narrow pre-validation operational-accounting clarification: the 11,520 count is the development experimental-grid interaction count; required non-inferential deterministic integrity fixtures may use at most 560 additional logical synthetic evaluations. No estimand, arm, margin, endpoint, or decision rule changed.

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

Development root used here: `mzib02-development-root-v1`.

Candidate pools and committee bootstrap indices are evaluator-generated deterministic public-control streams. Validation inputs/noise are evaluator-private streams and are not exposed to acquisition selectors. All target arms receive identical candidate pools, committee streams, target query noise, validation inputs, and validation noise for a cell.

Frozen stream-manifest SHA256:

`0df41ff2348c06e3a2515db59f37ce823d1a13cd01f9a6c5298b1e0f496267d9`

Development root commitment, computed as SHA256 of the public root text:

`de3842dc120b88d025e26f7bb451de1dd460ad62783f4474ae02762dacf532cf`

## 6. Runtime source-file digests

These are the digests recorded in the final sealed development report and required to match before official validation:

| File | SHA256 |
|---|---|
| `docs/mzib0_2_preregistration.md` | `566b03e1d8281845893adb7700daeff0c0db61a2ac498adadc4317bb2a7adfef` |
| `marketzero/mzib.py` | `1e2bd249440fcb151f6221052c94f6ef9f891f18b199179b035b8d8a2689ca1c` |
| `marketzero/mzib02.py` | `c0be20a6ac30110006bd4686535a39c31df00ae812705b7652007dd64ce788a8` |
| `scripts/check_mzib02_development.py` | `fcfc0866a10a0e4d13a56612c89764631b7e30e8fbda00212d41bbb16dd8922a` |
| `scripts/run_mzib02_validation.py` | `901e21057b8c59776fdef64688461cc0f1444b77e3a50ceef84102c60fbd27ff` |
| `tests/test_mzib02.py` | `399081fd6618f771f784deeab04468c75ab1ccf48b235f395dae0870998d1764` |

This source-file digest mechanism is deliberate: committing immutable evidence necessarily changes the git revision even when runtime source is unchanged.

## 7. Test results

Targeted MZIB-0.2 tests:

```text
pytest -q tests/test_mzib02.py
14 passed
```

Full repository suite at the final runtime source revision:

```text
pytest -q tests --disable-warnings
950 passed, exit code 0
```

## 8. Final development evidence bundle

Final sealed development evidence:

`results/mzib02_development/mzib02_sealed_dev_v12_0a0f26b_evidence.jsonl.gz`

Final integrity report:

`results/mzib02_development/mzib02_sealed_dev_v12_0a0f26b_integrity_report.json`

Evidence integrity:

- gzip SHA256: `cba96950db0117893b925dcf55c438c88511f1e819d5fafd5aa33d62668ca48a`
- compressed bytes: `2,704,634`
- raw bytes before compression: `9,437,688`
- raw SHA256: `9c2d351575f5cc3f520f289eeda17f74a4be8718265fff38f3e65e3040fad337`
- integrity-report SHA256: `1749dfdd55baff2dca98613f35b17ce515d8f7d3e102d40fa5354dcaeeeff70d`

The evidence metadata contains the protocol version, source revision, environment, preregistration hash, stream-manifest hash, root commitment, research-only flags, timestamps, integrity checks, and source-file digests. A run-level `integrity` record is included in the evidence records.

No efficacy analysis was performed on development outcomes.

## 9. Query accounting

Final development logical evaluation accounting:

- experimental-grid queries: `11,520`;
- deterministic integrity-fixture logical evaluations: `560`;
- total logical evaluations: `12,080`;
- fixture cap: `560`.

The fixture queries are non-inferential correctness probes, not experimental episodes. They are disclosed separately under the v1.2 operational clarification and are included in wall/memory resource measurement.

## 10. Development integrity results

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

## 11. Resource measurements and validation projection

Measured final development run:

- wall time after evidence serialization closes: `37.47673833199951` seconds;
- maximum RSS, current process: approximately `135.24 MiB`;
- CPU count: 8;
- platform: Linux x86_64;
- Python `3.10.12`;
- NumPy `2.2.6`;
- SciPy `1.15.3`.

Linear projection from 12 development blocks to 144 validation blocks:

- projected validation wall time: approximately `449.72` seconds;
- hard validation wall cap: `10,800` seconds;
- projected compressed evidence: approximately `32,455,608` bytes before analysis-sidecar overhead;
- hard compressed evidence-plus-sidecar cap: `104,857,600` bytes;
- hard memory cap: `8,589,934,592` bytes.

Memory is measured for the current process. The present implementation is single-process; if multiprocessing or worker trees are introduced later, process-tree memory accounting must be added and rerun before validation.

## 12. Validation-runner controls implemented but not executed

`scripts/run_mzib02_validation.py` exists but was not run. It now requires all of the following:

- `--validation-root-file` outside the repository;
- `--validation-root-commitment` matching the root-file SHA256;
- `--validation-authorization-token OFFICIAL_VALIDATION_AUTHORIZED`;
- `--development-integrity-report` pointing to a passing complete 12-block development report;
- `--development-integrity-report-sha256` matching that report exactly;
- report protocol version, deterministic replay, complete integrity result, budget, validation count, and source-file digests matching the current runtime source;
- wall-time cap enforcement through serialization close;
- memory cap enforcement through serialization close;
- combined compressed evidence-plus-analysis-sidecar cap enforcement before immutable publication.

Validation artifacts are first serialized and closed as temporary files. Final wall/memory caps are checked, and only then are the files renamed into immutable final paths. If caps fail, no final scientific decision artifact is published by the runner.

No validation root file was generated. No validation commitment was produced. No official validation authorization token was supplied or used.

## 13. Reproduction instructions

From a clean checkout with the exact source-file digests above:

```bash
python -m pytest -q tests/test_mzib02.py
python -m pytest -q tests --disable-warnings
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
- wall time under one minute on the audited machine;
- evidence compressed size around 2.6–2.8 MiB.

Do not run `scripts/run_mzib02_validation.py` until a separate explicit official-validation authorization, validation root commitment procedure, and independent audit approval exist.

## 14. Review remediation recorded

The first automated implementation review found seven issues. All were corrected before this handoff:

1. validation adoption now requires certified deterministic replay/integrity evidence;
2. replay copying is compatible with NumPy 1.26 even though the frozen scientific environment uses NumPy 2.2.6;
3. validation resource/evidence caps include serialization and the analysis sidecar before publication;
4. constant null signals no longer produce meaningless residue-inflated normalized errors;
5. development resource measurement includes evidence compression;
6. development fixture query accounting is explicit in v1.2;
7. evidence metadata now carries frozen preregistration, stream-manifest, source-revision, and root-commitment provenance.

## 15. Known limitations and risks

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
13. The v1.2 fixture-accounting clarification is an operational amendment and must be independently reviewed before validation even though it changes no scientific estimand or decision rule.

## 16. Decision boundary for the next phase

The next scientifically valid step is independent audit of this implementation, the v1.2 operational clarification, and this handoff. Official validation may proceed only after explicit authorization that includes the validation-root generation/commitment ceremony. If implementation changes are required, the scientific protocol must be re-frozen or explicitly amendment-versioned before validation.
