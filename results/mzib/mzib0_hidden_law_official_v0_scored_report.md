# MZIB-0 hidden-law benchmark report

Created UTC: `2026-12-20T14:14:35.252499+00:00`
Preregistration SHA256: `07034b00eaf73c96456105186654d90774339193e4d0ee1a62b9d68c9bb1fad4`

Research-only synthetic intelligence benchmark. This is not market alpha and not a trading result.

## Agent summary

| agent | non-null mean NRMSE | non-null mean prediction score | median queries to target | null false-claim rate | mean confidence null | mean confidence non-null |
|---|---:|---:|---:|---:|---:|---:|
| `active_evidence` | 0.1531 | 0.8469 | 16.0 | 0.000 | 0.000 | 0.796 |
| `fixed_diversity` | 0.1589 | 0.8411 | 12.0 | 0.000 | 0.000 | 0.782 |
| `random_uniform` | 0.1929 | 0.8071 | 17.0 | 0.000 | 0.000 | 0.742 |

## Paired active comparisons

| comparison | pairs | active win rate | mean active-baseline NRMSE |
|---|---:|---:|---:|
| `active_vs_fixed_diversity` | 72 | 0.597 | -0.0058 |
| `active_vs_random_uniform` | 72 | 0.944 | -0.0398 |

## Frozen acceptance criteria

- `active_beats_diversity_mean_nrmse`: **True**
- `active_beats_random_mean_nrmse`: **True**
- `active_median_queries_not_worse_than_diversity_by_one`: **False**
- `active_median_queries_not_worse_than_random_by_one`: **True**
- `active_null_false_claim_within_10pp_of_diversity`: **True**
- `active_null_false_claim_within_10pp_of_random`: **True**
- `all_pass`: **False**
- `at_least_24_unique_seeds`: **True**

## Family summary

| family | runs | mean NRMSE | false-claim rate |
|---|---:|---:|---:|
| `additive_sparse` | 72 | 0.1378 | 0.986 |
| `interaction_only` | 72 | 0.1725 | 1.000 |
| `null` | 72 | 1.4825 | 0.000 |
| `regime_switch` | 72 | 0.1946 | 0.917 |
