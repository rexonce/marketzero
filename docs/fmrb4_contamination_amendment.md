# FMRB-4 Pre-Commitment Contamination-Control Amendment

Date: 2026-12-21
Protocol: `FMRB4-CONTRAST-SEL-v1.0`

## Event

During a pre-freeze interface smoke test, reward and policy rows were accidentally computed and printed for eight validation episodes before validation-root generation or public root commitment:

- assets: `A`, `AAL`, `ABNB`, `ABT`
- months: `2024-01`, `2024-02`

This was a protocol deviation. The original preregistration stated that no post-2024 validation outcome had been generated or inspected. That statement was true when written, but the later smoke test violated it for the eight episodes above.

## Scope and use

The exposure was limited to those eight asset/month episodes. It was not used to tune the action menu, margin, contexts, controllers, selective threshold, contrasts, cohort, or decision rules. No validation root existed at the time. The exposure did reveal a software defect in the evaluation dataframe accessor (`diff` column/method collision), which was fixed as an implementation bug rather than a performance-driven design change.

## Frozen control amendment

Before validation-root generation, the eight exposed episodes are quarantined from official evaluation:

```text
(A,2024-01), (A,2024-02),
(AAL,2024-01), (AAL,2024-02),
(ABNB,2024-01), (ABNB,2024-02),
(ABT,2024-01), (ABT,2024-02)
```

The official maximum evaluation count therefore changes from the original upper bound of 14,735 asset/month episodes to 14,727, before any additional missing-data exclusions. This is not a relaxation of the acceptance criteria: margins, contrasts, controller definitions, decision rules, and validation window remain unchanged.

The quarantined episodes remain in the causal complete-feedback memory exactly as they would have been available to a live research system after those episodes completed. Excluding them from memory would create an artificial censorship rule inconsistent with the frozen complete-feedback design. Their direct rewards are not included in official paired contrasts or oracle diagnostics.

## Interpretation boundary

This amendment does not restore perfect pre-registration purity: human exposure to eight early validation outcomes cannot be undone. The official validation report must disclose this deviation alongside the result. The quarantine is a contamination-control measure, not evidence deletion and not a claim that the validation is perfectly untouched.
