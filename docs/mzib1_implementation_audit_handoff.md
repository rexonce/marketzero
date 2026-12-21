# MZIB-1 implementation audit handoff

**Status:** implementation frozen for audit. Research-only synthetic benchmark. No market alpha, trading readiness, profitability, or superintelligence claim. Official validation has **not** been run; no MZIB-1 validation root exists yet; no MZIB-1 validation outcome has been generated or inspected.

## 1. Frozen scientific protocol

Protocol version: `MZIB1-CRPL-SCIENCE-v1.0`

Preregistration: `docs/mzib1_cross_episode_preregistration.md`  
SHA256: `934ee415ea0cd2e7f684e35200ad2aa394251a18365f6d8cf037172220f0b5bb`

Roadmap: `docs/mzib1_scientific_roadmap.md`

Implementation commit at development seal:

`61e9e72742517cf5b838f7d294fce6dd6519d507`

Relevant frozen source digests recorded in the development report:

| File | SHA256 |
|---|---|
| `marketzero/mzib1.py` | `f606eda982aa90cd8d2684f01936b1a0c870f650759f6aed1727820834e352b6` |
| `scripts/check_mzib1_development.py` | `0c1fa7033aac1431bbd26b559149e7c4f833d3d86839de2c05a9aa5fa6b12946` |
| `scripts/run_mzib1_validation.py` | `2a4081ef569a27a8b4cdb1bf1e5a47890f1442308302d988473e6f43ca3372a0` |
| `tests/test_mzib1.py` | `73cd966d0641ca4cda7434024168f08bd4d8598fac2185c6b41cab7c4791f6d4` |

Runtime environment: Python `3.10.12`, NumPy `2.2.6`, SciPy `1.15.3`.

## 2. Development seal

Development evidence:

`results/mzib1_development/mzib1_sealed_dev_v10_initial_evidence.jsonl.gz`

- gzip SHA256: `d9947e5a8a9f5f1f9f21dfb83a9b8bedba8588bc750c4afbd5f903e438b29d59`
- compressed bytes: `3,749,308`
- raw bytes before compression: `13,814,814`
- raw SHA256: `864c5515b4b6ad035ca3dd0cea158c0e06f9561cb173fb6e844be71fa1cab21d`

Development integrity report:

`results/mzib1_development/mzib1_sealed_dev_v10_initial_integrity_report.json`

- SHA256: `1f3eab80de9fe5094f45b5a3b86fd42a8c8cfa14c04d5ed84d07992174bcf084`
- all integrity checks: **true**
- efficacy analysis performed: **false**
- development low-level interactions: `82,944`
- wall time: `298.3285431149998` seconds
- maximum RSS of the single process: `118,976,512` bytes
- evidence compressed size within the 100 MiB validation cap: **true**
- linear validation wall-time projection at the measured rate: `3,182.1711265599974` seconds, below the 10,800-second validation cap

The development oracle controller used fixed dummy semantic policy `fixed_diversity` only to exercise plumbing. Because the oracle ceiling is validation-data-dependent, this dummy is not an oracle estimate and must not be interpreted as development efficacy evidence.

## 3. Integrity coverage

The sealed development report verifies, among other controls:

- deterministic low-level replay;
- validation-information isolation from acquisition;
- unchosen-reward invisibility for `meta_epsilon`;
- sensitivity to previously observed chosen rewards;
- exact initial sweeps for `meta_epsilon` and `sweep_then_greedy`;
- controller execution-order invariance;
- semantic label/permutation consistency;
- low-level Fixed/Geometry/Hybrid arm-order invariance;
- no mutation of low-level paths by controller actions;
- exact policy/controller row counts;
- exact audit-step count;
- duplicate and malformed evidence rejection;
- preregistration hash equality.

## 4. Independent local evidence replay

After the development seal, the evidence bundle was decompressed and replayed locally without using any validation material:

- evidence lines: `18,440`
- policy-outcome rows: `1,728`
- controller-step rows: `2,880`
- audit policy-step rows: `13,824`
- program references: `6`
- schema/commitment validator: passed
- low-level replay of development program 0 episode 0 reproduced final metrics, coordinate digests, outcome digests, and validation digest exactly
- controller replay of all five controllers for development program 0 reproduced the recorded trajectories exactly

This replay is an integrity check only, not an efficacy analysis.

## 5. Test status

Targeted MZIB-1 tests: `14/14` passed after the frozen implementation.

Full repository test suite at the frozen implementation: `964` collected tests, exit code `0` (local run after the final implementation commit).

## 6. Scientific limitations that must not be erased

MZIB-1 is intentionally a minimal stationary, noncontextual cross-episode bandit. It does not vary the latent research environment across programs beyond label permutation and episode sampling. Previous MZIB-0.2 evidence indicates Geometry dominates Hybrid in every non-null family, so the menu ordering is likely to be stable. Therefore:

- PASS would establish only minimal feedback-based policy learning over a stationary menu;
- `sweep_then_greedy` may be sufficient, and continued ε-greedy exploration may not help;
- PASS would not establish contextual adaptation, nonstationary adaptation, open-ended scientific-question discovery, financial alpha, or superintelligence;
- null-world claim safety is not revalidated here;
- the oracle ceiling is non-deployable and data-dependent.

A next benchmark should vary latent research environments or provide contextual information so policy ordering is genuinely uncertain and environment-dependent.

## 7. Validation boundary

Before official validation, an independent executable seal must generate a new private 256-bit MZIB-1 validation root outside the repository with mode `600`, publish only its SHA256 commitment, and invoke `scripts/run_mzib1_validation.py` with the certified development report hash above. The validation root must not be printed, committed, or reused across validations.

