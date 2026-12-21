# MZIB-5 implementation freeze and development integrity handoff

Status: implementation freeze candidate before any private validation root and before any validation outcome.

## Frozen scientific protocol

- Protocol: `MZIB5-XPT-SCIENCE-v1.0`
- Preregistration: `docs/mzib5_xpt_preregistration.md`
- Preregistration SHA256: `c752d71d3dbfae6ca181d629e489497be35da52738df578717ad3124ca9c14d5`
- Implementation module: `marketzero/mzib5_xpt.py`
- Implementation module SHA256: `9f05aaa7b06eeacdc1d76588f4be207e863d7d131e2ab6cdd045313552cbf480`

The preregistration was committed before implementation validation, before validation-root generation, and before access to any validation outcome. Development results below were not used to tune the controller, endpoint, regimes, margins, or decision rules.

## Pre-validation review corrections

The first implementation-freeze candidate received three integrity corrections before any validation root existed: training-cost metadata is now independently checked during exact training replay, posterior diagnostics are reported by regime with component-weight paths and final weights, and the validation wall cap is cumulative across generation plus replay rather than reset per stage. Public training/development evidence was regenerated under the corrected module. Scientific episode, training-interaction, transfer-fit, and controller rows are exactly identical to the superseded candidate after excluding wall-time/provenance metadata; primary development contrasts are unchanged. The superseded candidate hashes remain visible in git history: training `ec85f2921da98e9f6691281ba2375ea71cd493476fed2bdede06001ceb0c228f`, development `eaef239f77c914c0da1bc8a6b0abf6ada13f2cdf550726686625f17694b85ca3`, manifest `a5bb5cee25799c33f8d5ecc642d20cb441c2e145a2966d5cbb37d9708cf496ee`.

## Public training and development evidence

Training evidence:

- Path: `results/mzib5_xpt_training/mzib5_xpt_training_evidence.jsonl.gz`
- SHA256: `011adb4dd1e229e0adba5c1198cdb5e2c9e812df3563893222c8b9d16f894af3`
- Compressed bytes: `12,095,050`
- Rows: `24,580` total; `12,288` episode rows and `12,288` chosen training-interaction rows
- Real transfer-fit SHA256: `d5e80befec5ddcbd5f0b4ba834a6c638ddd5aa142f13e536cd6647fbc710c3ed`
- Placebo transfer-fit SHA256: `9b69f46a62a950cb150aa10c782639cc46deda1d01107e05716c0c9e8cb44630`
- Training replay: exact episodes, exact chosen interactions, exact refit transfer parameters, zero mismatches

Development evidence:

- Path: `results/mzib5_xpt_development/mzib5_xpt_development_evidence.jsonl.gz`
- SHA256: `f2d9a397ac4f9b38b17da0bfdcd9130e9a6dcfad9603f670954a255c6cc55f6b`
- Compressed bytes: `3,635,667`
- Rows: `36,868` total; `3,072` episode rows and `33,792` controller rows
- Development manifest SHA256: `f2efbd71153badaf9296bec8e291ab7d2cc5cf95e3a7aa61518575070e74835a`
- Development replay: exact episodes and exact controllers, zero mismatches

## Integrity controls implemented

The development test suite verifies:

- exactly balanced persistent regime schedules and exactly balanced training-arm occurrence counts;
- independent stream roles across training, development, validation, episodes, noise, feedback, and controller choices;
- stable semantic arm identities with no hidden label permutation;
- no noiseless-error use in adaptive controller trajectories;
- no unchosen-reward use in adaptive controller trajectories;
- use of previously chosen rewards by within-program learners;
- memory reset and forced first-four sweep at every program boundary;
- no use of regime labels, true model identities, coefficient digests, or hidden noise scale in controller decisions;
- transfer fitting insensitive to noiseless training errors;
- placebo semantic-arm permutation disrupts coherent cross-program arm mapping;
- small-scale training and controller evidence validate structurally and replay exactly;
- corrupted controller evidence is rejected by exact replay;
- missing mixture posterior diagnostics are rejected.

## Development outcome, descriptive only

The public development analysis is **INCONCLUSIVE** for all three primary contrasts:

- within-epsilon minus transfer mean `0.000566`, interval `[-0.010760, 0.009725]`;
- fixed-p1 minus transfer mean `0.006877`, interval `[-0.002576, 0.021374]`;
- placebo minus transfer mean `0.007981`, interval `[-0.006080, 0.019326]`.

Development labels include `FIXED_POLICY_DOMINATES`, `REGIME_DEPENDENT`, `EARLY_ONLY_EFFECT`, and `TRAINING_COST_DOMINATES`. The most important caveat is regime dependence: transfer helped misspecified-mean programs substantially but hurt heavy-tail programs in this small development sample. The heavy-tail harm appears consistent with the frozen training fit choosing `p0` from a very small noisy training reward advantage. This is not treated as a bug and was not repaired post hoc; it is exactly the kind of fragile cross-program inference the private validation must evaluate.

The pilot power projection did **not** transport cleanly to the independent MZIB-5 training/development streams. This weakens the expectation of a validation PASS but does not authorize changing the frozen benchmark or controller.

## Resource feasibility projection

Measured public generation:

- training: `483.011s`, 64 programs, compressed evidence `11.54MiB`;
- development generation: `94.274s`, 16 programs, compressed evidence `3.47MiB`.

Linear validation projection from 16 to 128 programs:

- compressed validation evidence roughly `27.7MiB`, below the `100MiB` cap including small analysis/replay sidecars;
- validation generation roughly `754s` and exact replay roughly the same order, below the three-hour cumulative cap;
- parent-process memory in development sealing remained below `0.5GiB`; validation is projected below the `4GiB` runner cap, though total worker memory is separately monitored operationally.

These are feasibility projections only, not validation outcomes.

## Test verification

The full repository suite completed with exit code 0 in the isolated MZIB-5 worktree: 1,032 tests. The 12 MZIB-5-specific tests are included in that total.

## Validation boundary

No private validation root exists at the time of this handoff. No validation evidence has been generated or inspected. Official validation may occur exactly once only after:

1. this implementation freeze is public;
2. the development manifest digest above is public;
3. a fresh 256-bit lowercase-hex root is generated outside the repository with owner-only permissions;
4. only its SHA256 commitment is published before validation;
5. the guarded runner verifies module, training evidence, development evidence, numerical pinning, exact replay, root commitment, artifact no-overwrite, memory, wall time, and evidence-size caps.
