# MZIB-0.2 official validation analysis

**Status:** official validation complete under `MZIB02-SCIENCE-v1.2`. Research-only synthetic intelligence benchmark. This is not market alpha, financial profitability evidence, or evidence of superintelligence.

**Decision:** **FAIL** for Primary Committee Efficacy. Hybrid is **not** research-shortlisted. No post-result top-up, arm addition, threshold change, or benchmark redesign was performed.

## 1. Frozen artifacts and commitments

Private validation root: generated outside the repository with mode `600`; the root itself is not published or committed.

Validation root commitment:

`56a4987f4f4b324826939d9d01a644c81c410cb5d11a03902389ce065c444d25`

Certified development integrity report:

`results/mzib02_development/mzib02_sealed_dev_v12_0db3a0f_integrity_report.json`  
SHA256: `0deedbca1db5f3ba320c6e75c8178e031aa56d834930747247e8b7dba9a47f64`

Official evidence:

`results/mzib02_validation/mzib02_validation_official_v12_initial_evidence.jsonl.gz`

- gzip SHA256: `19ce3e7fd3e7cfbbfd1f64292dde5372e73e3023fbddfebcaa4827953ca747fa`
- compressed bytes: `32,444,623`
- raw bytes before compression: `113,228,838`
- raw SHA256: `1f6f0494a78a2430ee77d330fdb444e758ccd76ee17ea2921fc80943b8c071fc`

Official analysis sidecar:

`results/mzib02_validation/mzib02_validation_official_v12_initial_analysis.json`

- file SHA256: `ae71af24aa70ef7b874df28d3dd7c9cd03bb95083b9a51d1a986070d19da795c`
- evidence-plus-compressed-analysis total: `32,446,079` bytes
- validation wall time: `474.21264231799796` seconds
- analysis replay from the evidence rows reproduced the frozen analysis object exactly; canonical analysis digest: `f90cb1d380b064a19f9e80aaa9388bc0ccfe59203eab3d5900f7a8e1d68e4f05`

Bootstrap matrix: seed `2026122002`, shape `(20000, 144)`, SHA256 `f797f41915af75c4b43663618004a3d8cceff6f35ee17498f71f2766538b8e53`.

## 2. Preregistered confirmatory outcome

Positive values favor Hybrid because lower NRMSE is better.

| Contrast | Mean | 95% interval | Wins/losses over 144 blocks | Decision |
|---|---:|---:|---:|---|
| `A = G − H` | `-0.0133948` | `[-0.0148355, -0.0119666]` | `7 / 137` | **FAIL** |
| `B = R − H` | `-0.0001283` | `[-0.0019814, +0.0016466]` | `72 / 72` | `NOT_TESTED_CONFIRMATORILY` |
| `C = G − R` | `-0.0132665` | `[-0.0147406, -0.0117955]` | `9 / 135` | descriptive |
| `F − H` | `+0.0081370` | `[+0.0062067, +0.0100518]` | `106 / 38` | descriptive |

Arithmetic identity check: maximum absolute error `6.94e-18` for `A = B + C`.

Adoption gate:

- `research_shortlist`: **false**
- Hybrid null claims: `0 / 144`
- exact one-sided 95% upper bound for null-claim probability: `0.0205888`
- cost decision: `COST_DECISION_DEFERRED`

The primary failure is decisive under the frozen rule because the upper bound for `A` is below the practical margin `0.005`. The entire interval is also below zero descriptively, so the observed direction is opposite to Hybrid superiority; however, the preregistration licenses only **FAIL against the practical target**, not a separate confirmatory harm claim.

## 3. Direct interpretation

The correct scientific interpretation is narrow but strong:

1. In this correctly specified, homoskedastic, fixed-basis benchmark, the current outcome-dependent Hybrid acquisition is worse than geometry-only experimental design.
2. Ghost Replay and Hybrid have almost identical final performance descriptively (`B` mean `-0.000128`) even though their post-prefix query paths diverge substantially.
3. Because `C` is almost as negative as `A`, most of Hybrid's deficit relative to Geometry appears in the adaptive committee machinery itself, not specifically in coupling that machinery to target-episode outcomes.
4. Hybrid remains better than Fixed Diversity (`F − H` positive), but that does not rescue it because Geometry dominates Hybrid and is the stronger control.
5. Zero null claims are good safety evidence for this benchmark, but they do not imply predictive superiority or real-world discovery safety.

This is a successful falsification result: the benchmark rejected a plausible mechanism. It is not evidence that adaptive experimentation is generally inferior, and it is not evidence about financial markets.

## 4. Secondary endpoints

Mean noiseless normalized RMSE over non-null target episodes:

| Arm | Noiseless normalized RMSE | Mean post-warmup noisy NRMSE | Null claim rate |
|---|---:|---:|---:|
| Fixed Diversity | `0.123309` | `0.290343` | `0.0` |
| Geometry-Only | `0.093642` | `0.259404` | `0.0` |
| Ghost Replay | `0.112164` | `0.282131` | `0.0` |
| Hybrid Original | `0.112722` | `0.282705` | `0.0` |

The noiseless ordering matches the noisy endpoint ordering. Therefore the primary result is not merely an artifact of validation-noise realization.

Mean final noisy NRMSE by family:

| Family | Fixed | Geometry | Ghost | Hybrid |
|---|---:|---:|---:|---:|
| `additive_sparse` | `0.130059` | `0.115511` | `0.124778` | `0.125252` |
| `interaction_only` | `0.168564` | `0.146228` | `0.159705` | `0.159974` |
| `regime_switch` | `0.186761` | `0.159050` | `0.176105` | `0.175747` |

Paired `G − H` means were negative in every signal family: `-0.009741` additive, `-0.013746` interaction-only, and `-0.016697` regime-switch. The deficit is therefore not confined to one family, although this family breakdown is descriptive.

## 5. Exploratory mechanism diagnostics

These analyses are post hoc and hypothesis-generating only. They were not preregistered confirmatory tests.

### 5.1 Hybrid and Ghost paths diverge but perform the same

For non-null episodes, the mean same-index post-prefix coordinate distance between Hybrid and Ghost was approximately `1.75` in a four-dimensional `[-1,1]` input cube. Only about `5.3%` of post-prefix coordinates matched exactly. Thus the acquisition rule is genuinely outcome-sensitive and produces nearly independent adaptive paths under independent outcome streams.

Despite that large path divergence, final performance was almost identical. This is direct descriptive evidence that episode-specific outcome coupling had no measurable incremental value in these worlds.

### 5.2 Hybrid selects more extreme and less validation-covering points

Across 432 non-null target episodes:

| Metric | Fixed | Geometry | Ghost | Hybrid |
|---|---:|---:|---:|---:|
| Mean distance of a new post-prefix query to nearest prior query | `1.03626` | `0.76753` | `0.73962` | `0.73932` |
| Mean radius of post-prefix selected points | `1.27379` | `1.26130` | `1.36099` | `1.36127` |
| Mean final nearest-neighbor distance within query set | `0.91575` | `0.68108` | `0.64999` | `0.64874` |
| Mean validation-input distance to nearest query | `0.51801` | `0.55146` | `0.57087` | `0.57127` |

Hybrid and Ghost choose more extreme-radius points and cover random validation inputs less closely than Geometry. Fixed covers validation inputs best by this crude distance metric yet predicts worst, so input-space coverage alone is not the mechanism. The plausible interpretation is that Geometry targets useful high-leverage regions in the correct basis, while the committee term pushes acquisition too far toward extreme extrapolation regions.

### 5.3 Committee disagreement dominates Hybrid selection

In a reconstruction of the first 12 validation blocks across the three signal families (1,296 post-prefix selections):

- mean Pearson correlation between posterior variance and committee variance across candidates: `0.0235`;
- mean z-scored posterior variance of the selected candidate: `1.866`;
- mean z-scored committee variance of the selected candidate: `3.719`;
- mean posterior-only rank of the selected candidate: `52.7` of 256;
- mean committee-only rank of the selected candidate: `12.5` of 256;
- Hybrid selected the same candidate as Geometry in only `17.98%` of reconstructed selections;
- mean selected radius `1.368`, versus mean radius `1.192` for the candidate Geometry would have selected.

Thus Hybrid is not merely adding a small outcome-dependent correction to geometric design. In practice, the committee term often dominates selection and sends the agent to a different, more extreme part of input space.

### 5.4 Noise sensitivity grows during acquisition

In a reconstruction of the first four validation blocks, observed-committee variance was compared with counterfactual noiseless-outcome committee variance at the same coordinates:

- mean observed/noiseless committee-correlation across candidates: `0.8958` overall;
- correlation decreased from about `0.994` at query 12 to about `0.717` at query 47;
- the same combined acquisition maximizer was retained in only `63.43%` of selections;
- the observed/noiseless committee scale ratio rose to about `1.671` by query 47.

This supports noise sensitivity as part of the failure mechanism, especially later in acquisition. It does **not** prove that pure noise chasing is the whole mechanism: early committee variance is also strongly dependent on noiseless outcome structure and bootstrap resampling geometry.

## 6. What this experiment does and does not establish

Established within this narrow benchmark:

- the current Hybrid acquisition rule fails its practical superiority target against Geometry;
- episode-specific outcome coupling has no measurable benefit in the descriptive Ghost comparison;
- the failure is consistent across all three non-null world families;
- the failure is visible in noiseless error, not only noisy validation error;
- the current committee term materially changes query selection toward extreme regions.

Not established:

- no general claim that active learning is harmful;
- no claim that outcome feedback is useless in heteroskedastic, misspecified, costly, or nonstationary worlds;
- no cross-episode research-policy learning claim;
- no open-ended scientific-question discovery claim;
- no financial alpha, paper-trading readiness, or superintelligence claim.

## 7. Scientific consequence for the next loop

The current Hybrid acquisition rule should **not** be promoted, scaled, or used as the main intelligence mechanism. Geometry-only design becomes the stronger frozen control for the next benchmark generation.

The failure also clarifies the next falsifiable hypothesis: outcome feedback may only have measurable value when the environment contains information that geometry alone cannot represent, such as heteroskedastic noise, model misspecification, irrelevant basis dimensions, observation costs, or nonstationary regime structure. That hypothesis must be tested in a separately frozen MZIB-1 protocol, not by retroactively tuning MZIB-0.2.

A scientifically justified MZIB-1 must therefore test at least two distinct capabilities separately:

1. whether outcome feedback helps within episodes when outcomes carry information unavailable to geometry;
2. whether a research policy improves across episodes from accumulated experience.

The second capability is the actual long-term mission and remains untested.
