# Funding epistemic audit — mechanism, missing past, unknown future

This document records the first implementation step of the scientific-reset critique. It is research infrastructure only and is not a claim of executable alpha.

## Required separation

Funding evidence must never be scored as one undifferentiated stream:

1. **Mechanism reconstruction**: reconstructing an already observed funding mechanism from archival/public evidence. This can validate understanding of exchange mechanics, but it is not a forecast.
2. **Missing-past reconstruction**: filling missing historical observations using later immutable evidence. This is useful for research, but evidence captured after the fact must not be relabelled as point-in-time knowledge.
3. **Unknown-future forecasting**: a frozen prediction made before the target settlement using only data causally available at freeze time. This is the only mode that can test forward predictive intelligence.

## Corrections implemented here

- Premium reconstruction now preserves each minute's true position in the funding interval when archive minutes are missing. The previous scheme renumbered surviving minutes `1..n`, compressed gaps, and overweighted later holes. Full-coverage intervals are unchanged; gapped intervals change.
- Reconstructed funding rows are explicitly labelled `mechanism_reconstruction` and carry a gap-preserving weighting-scheme version.
- Mark-price actual extraction no longer converts a missing funding-rate field to zero. Explicit zero remains valid evidence; missing evidence is skipped.
- Forecast crosscheck rows are explicitly labelled `unknown_future_forecast` when they are frozen before the settlement.
- Leverage/IMN evidence in impact-premium backfills is now namespaced as either `point_in_time_capture` or `retrospective_unchanged_proof`; retrospective proof is marked not strictly point-in-time causal, and minute rows are labelled `missing_past_reconstruction`.
- Backfill leverage selection is per depth sample rather than per minute, so mid-minute bracket changes cannot contaminate earlier samples.
- Append-only reconstruction rows carry `backfill_algorithm_version`. Corrected reruns append superseding rows only when the reconstruction signature changes.
- If a scanned historical minute can no longer be reconstructed under current evidence rules, the backfill appends an explicit `reconstruction_invalidated` tombstone. Forecast selection ignores evidence written before the latest invalidation unless a later correction supersedes it; tombstones never invalidate live-recorded rows lacking backfill provenance.

## Remaining known limitations

- Minute OHLC means still approximate Binance's underlying five-second premium sequence.
- Public archive semantics around the post-2026-12-03 off-hours coefficient remain unresolved: if the archive is already adjusted, applying the coefficient again would double-count it.
- Holidays, emergency closures, maintenance-margin caps/floors, and special funding events are not fully represented by the weekly off-hours calendar.
- Static IMN paths outside the leverage-aware backfill remain deprecated for causal correctness unless explicitly labelled noncausal.
- No result in this document validates market profitability.
