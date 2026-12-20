# MZIB-0 hidden-law benchmark report

Created UTC: `2026-12-20T14:22:17.266369+00:00`
Preregistration SHA256: `2180f369ea5ab4d52e07f4472d7ebcbf3964629ddfafafd19850e4d7af387455`

Research-only synthetic intelligence benchmark. This is not market alpha and not a trading result.

## Agent summary

| agent | non-null mean NRMSE | non-null mean prediction score | median queries to target | null false-claim rate | mean confidence null | mean confidence non-null |
|---|---:|---:|---:|---:|---:|---:|
| `active_evidence` | 0.1600 | 0.8400 | 17.0 | 0.000 | 0.000 | 0.794 |
| `fixed_diversity` | 0.1607 | 0.8393 | 13.0 | 0.000 | 0.000 | 0.771 |
| `hybrid_diversity_active` | 0.1581 | 0.8419 | 13.0 | 0.000 | 0.000 | 0.798 |

## Paired active comparisons

| comparison | pairs | active win rate | mean active-baseline NRMSE |
|---|---:|---:|---:|
| `active_vs_fixed_diversity_replication` | 72 | 0.458 | -0.0007 |
| `hybrid_vs_active_evidence` | 72 | 0.528 | -0.0019 |
| `hybrid_vs_fixed_diversity` | 72 | 0.528 | -0.0026 |

## Frozen acceptance criteria

- `all_pass`: **True**
- `at_least_24_unique_seeds`: **True**
- `hybrid_beats_active_mean_nrmse`: **True**
- `hybrid_beats_diversity_mean_nrmse`: **True**
- `hybrid_median_queries_not_worse_than_active`: **True**
- `hybrid_median_queries_not_worse_than_diversity`: **True**
- `hybrid_null_false_claim_within_10pp_of_active`: **True**
- `hybrid_null_false_claim_within_10pp_of_diversity`: **True**

## Family summary

| family | runs | mean NRMSE | false-claim rate |
|---|---:|---:|---:|
| `additive_sparse` | 72 | 0.1231 | 1.000 |
| `interaction_only` | 72 | 0.1691 | 1.000 |
| `null` | 72 | 1.3799 | 0.000 |
| `regime_switch` | 72 | 0.1866 | 0.958 |
