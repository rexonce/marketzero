# MZIB-0.1 hybrid adaptation result analysis

Status: research-only synthetic intelligence benchmark. This is not market alpha, profitability evidence, or evidence of superintelligence.

## Frozen outcome

The first official MZIB-0.1 run used fresh seeds 24 through 47 and the frozen comparison agents `fixed_diversity`, `active_evidence`, and `hybrid_diversity_active`. All frozen binary acceptance checks passed:

- hybrid mean non-null NRMSE: **0.1581**
- fixed-diversity mean non-null NRMSE: **0.1607**
- active-evidence mean non-null NRMSE: **0.1600**
- hybrid/fixed median queries to target: **13 / 13**
- active median queries to target: **17**
- null false-claim rate: **0.000** for all three agents

The immutable run artifacts are:

- `results/mzib/mzib0_hidden_law_official_v0_1_hybrid.jsonl`
- `results/mzib/mzib0_hidden_law_official_v0_1_hybrid_summary.json`
- `results/mzib/mzib0_hidden_law_official_v0_1_hybrid_report.md`

## Scientific interpretation

This is a **weak positive under the frozen letter of MZIB-0.1, not strong evidence yet**.

The hybrid effect is small:

- hybrid minus fixed diversity mean NRMSE: **-0.00262**
- hybrid minus active evidence mean NRMSE: **-0.00192**
- paired win rate against either control: **52.8%**
- exploratory paired-bootstrap 90% intervals include zero:
  - versus fixed diversity approximately **[-0.00696, +0.00154]**
  - versus active evidence approximately **[-0.00593, +0.00217]**

Hybrid's clearer advantage is sample efficiency relative to pure active evidence: mean query difference approximately **-2.99**, median **-3**, with hybrid faster in about **73.6%** of paired episodes. It does not materially improve query count relative to pure fixed diversity.

The fresh-seed replication also weakens the original MZIB-0 interpretation: pure active evidence had essentially no mean-NRMSE advantage over fixed diversity on these seeds (**0.1600 vs 0.1607**), whereas the original 0–23 run showed a larger difference. Therefore the original active-learning result should not be treated as robust without more seeds.

## Falsifiable conclusion

MZIB-0.1 supports the narrower claim that broad initial coverage can reduce pure active evidence's query inefficiency. It does **not** yet establish a practically meaningful hidden-law discovery advantage in final prediction error. The all-pass result is partly an artifact of binary thresholds that did not require a minimum effect size or statistical exclusion of zero.

## Next frozen experiment

Before implementation, MZIB-0.2 should freeze:

1. at least 48 fresh seeds;
2. a minimum mean paired NRMSE improvement, not merely any positive difference;
3. paired bootstrap or permutation uncertainty intervals as part of acceptance;
4. a sample-efficiency criterion requiring improvement over fixed diversity, not merely non-inferiority;
5. a strong-control agent that uses the same committee/adaptive machinery but receives coverage-randomized initial queries, separating coverage from the exact fixed sequence.

Until then, the scientifically honest status is: **hybrid coverage-plus-adaptation is a promising but unproven experiment-selection mechanism.**
