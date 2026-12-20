# MZIB-0.1 preregistration — does adaptive querying add value beyond coverage?

Frozen before implementing the hybrid agent and before running any MZIB-0.1 result.

## Motivation

MZIB-0 failed its all-pass rule because `active_evidence` slightly improved final post-lock normalized RMSE but reached the target more slowly than fixed diversity, especially in interaction-only worlds. One causal mechanism is consistent with that failure: early random initialization may under-cover the input space, while later uncertainty/disagreement acquisition may over-focus on boundary regions. This is a hypothesis, not a proven explanation.

## Scientific question

Does adaptive querying add measurable value after controlling for early space-filling coverage?

## Confirmation design

Use the same worlds, basis library, query budget, noise process, final ridge estimator, validation procedure, metrics, and null controls as MZIB-0. Use fresh confirmation seeds `24..47`, not the MZIB-0 seeds `0..23`.

Agents:

- `fixed_diversity`: unchanged passive space-filling control.
- `active_evidence`: unchanged MZIB-0 active control.
- `hybrid_diversity_active`: first 12 queries follow the fixed-diversity sequence; remaining queries use the same active evidence acquisition as `active_evidence`. Final estimation is unchanged.

## Frozen primary comparisons

1. `hybrid_diversity_active` versus `fixed_diversity` tests whether adaptation adds value beyond coverage.
2. `hybrid_diversity_active` versus `active_evidence` tests whether early under-coverage explains the MZIB-0 sample-efficiency failure.
3. `active_evidence` versus `fixed_diversity` is reported as a replication diagnostic, not a success criterion.

## Acceptance criteria

MZIB-0.1 supports the adaptation hypothesis only if all hold in non-null worlds:

- hybrid mean post-lock normalized RMSE is lower than fixed diversity;
- hybrid median queries-to-target is no worse than fixed diversity;
- hybrid mean post-lock normalized RMSE is lower than original active;
- hybrid median queries-to-target is no worse than original active;
- hybrid null false-claim rate is no more than 10 percentage points above either control;
- all 24 fresh seeds and all families are reported.

If these do not hold, the result is negative. Possible outcomes are scientifically distinct:

- hybrid fails to beat fixed diversity: adaptive acquisition adds little beyond coverage;
- hybrid fails to beat original active: early coverage does not explain the failure;
- hybrid beats both: evidence that scientific value comes from coverage-plus-adaptation rather than either alone.

## Non-claims

This remains a synthetic experiment-design benchmark. It is not market alpha, not a profitability test, and not evidence of superintelligence.
