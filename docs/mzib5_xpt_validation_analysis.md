# MZIB-5 Official Validation Analysis — Cross-Program Transfer

Status: official validation archive. Research-only synthetic benchmark. This is not market-alpha evidence, not question discovery, and not paper-trading readiness.

## 1. Frozen provenance

- protocol: `MZIB5-XPT-SCIENCE-v1.0`
- preregistration SHA256: `c752d71d3dbfae6ca181d629e489497be35da52738df578717ad3124ca9c14d5`
- validation-root commitment published before validation: `ebb710207ef9199663f664f8898f030e694cc34a48da08da820881282844d7a4`
- label: `official_v1`
- programs: 128 validation programs, exactly 32 per regime; 192 episodes per program
- primary endpoint: mean noiseless validation error in episodes 0–47
- analysis bootstrap: 20,000 stratified draws, seed `2026122405`
- margin: `0.005` noiseless normalized-RMSE units

Artifact hashes:

- evidence SHA256: `a2dfa964c5e7f13d3d37d353c18acbc9a585de2b46fba68f9263f2971e27406c`
- analysis SHA256: `2b1d239f3c9bfa2c1ee40f146f724716f82ac7d1269d1f0716fb98d2151cc929`
- replay SHA256: `b0017ba822d575993094b0e20b7aceb55dd35ccdd77cb1ccfbe3f7fe92056110`
- manifest SHA256: `53db3c57805b45165d724b75070af416e1a7445e511e233073432b71e1a28c68`

Resource/integrity facts:

- generation wall time: `887.6966682519997` seconds
- replay wall time: `973.590341425006` seconds
- total wall time: `1861.2880003169994` seconds
- max RSS: `1,163,878,400` bytes
- compressed evidence bytes: `29,109,212`
- episode rows: `24,576`
- replay exact: `true`
- episode mismatches: `0`
- controller mismatches: `0`
- coefficient fallbacks: `0`
- nonfinite policy metrics: `0`

## 2. Official decision

**INCONCLUSIVE** under the frozen decision rules.

The semantic-transfer mechanism contrast passed, but both practical/within-program contrasts were inconclusive. Because the frozen benchmark PASS required all three primary contrasts to pass, the overall result is not a PASS. Because none of the frozen contrasts decisively failed under the frozen FAIL rule, the overall result is also not a FAIL.

| primary contrast, positive favoring transfer | mean | 95% bootstrap interval | contrast decision |
|---|---:|---:|---|
| `within_epsilon - transfer` | `0.004570589067847748` | `[0.0008148482657104879, 0.008167672049994046]` | INCONCLUSIVE |
| `fixed_p1 - transfer` | `0.0063267444710573256` | `[0.003239797165752656, 0.009422791868063527]` | INCONCLUSIVE |
| `placebo - transfer` | `0.012501226329667967` | `[0.008580738929996525, 0.016471251625075654]` | PASS |

Mean first-quarter errors:

| controller | mean error |
|---|---:|
| latent mixture transfer | `0.35227472572400836` |
| within-epsilon | `0.3568453147918561` |
| fixed `p1` | `0.3586014701950656` |
| placebo mixture transfer | `0.3647759520536763` |
| uniform random | `0.3580508946093992` |
| sweep-then-greedy | `0.3554530875450913` |
| oracle best fixed (noncausal diagnostic) | `0.3404268299521205` |
| oracle per episode (noncausal diagnostic) | `0.29399032512962303` |

Secondary contrasts were also inconclusive:

- `uniform_random - transfer`: mean `0.0057761688853908855`, interval `[0.002693450308125773, 0.008826110622451587]`;
- `sweep_then_greedy - transfer`: mean `0.0031783618210829805`, interval `[-0.0004117620712115434, 0.006598429800992825]`.

## 3. Regime dependence

The effect is strongly regime-dependent. Positive differences favor transfer.

| regime | within − transfer | fixed p1 − transfer | placebo − transfer |
|---|---:|---:|---:|
| correct Gaussian | `0.005276685758143789` | `0.0016347662690596228` | `0.01428874850656411` |
| heavy-tail noise | `-0.021815746122280252` | `-0.030724443981975477` | `-0.02577016774750357` |
| low-noise correct | `0.0012598632210757234` | `-0.001812547932814495` | `0.003730636737891914` |
| misspecified mean | `0.03356155341445173` | `0.05620920352995966` | `0.057755687821719415` |

The misspecified-mean regime contributes a large benefit: transfer selects `p0`, matching the oracle best fixed arm in that regime. The heavy-tail regime shows the opposite failure: transfer also collapses to `p0`, but the oracle-best-fixed diagnostic never selects `p0` in any validation heavy-tail program. Thus the semantic-transfer mechanism is real enough to beat the scrambled placebo overall, but the learned training relation is not reliably aligned with noiseless deployable quality across regimes.

## 4. Early-only and oracle-gap diagnostics

The frozen analysis attaches labels:

- `REGIME_DEPENDENT`
- `EARLY_ONLY_EFFECT`
- `TRAINING_COST_DOMINATES`

Final-quarter means show no residual transfer advantage over within-program adaptation:

- transfer final quarter: `0.3466305890483247`
- within-epsilon final quarter: `0.34597454254310206`
- sweep-then-greedy final quarter: `0.3454724177432552`

The transfer controller remains materially above oracle diagnostics in the first quarter:

- transfer minus oracle best fixed: `0.011847895771887808`
- transfer minus oracle per episode: `0.05828440059438531`

Therefore even where transfer helps, it does not approach the noncausal oracle boundary.

## 5. Training-cost accounting

Training experience was expensive relative to validation benefit in normalized synthetic error units:

- total training interaction cost: `4342.080169872071` error units
- first-quarter transfer benefit: `28.081699232856565` error units (`0.006467337804516845` of training cost)
- all-episode transfer benefit: `50.401837119759364` error units (`0.011607762903475902` of training cost)

These units are not time or dollars and are non-primary. Nevertheless, they are a severe practicality warning: the measured validation benefit is small compared with the cost of accumulating the training experience.

## 6. Reward-feedback alignment

Reward and noiseless error were often rank-aligned within episodes, especially in misspecified-mean worlds, but alignment was imperfect:

- mean first-quarter reward/error correlations by regime were approximately `0.864` correct Gaussian, `0.853` heavy-tail, `0.814` low-noise correct, and `0.951` misspecified mean;
- best-reward is best-error rates were approximately `0.801`, `0.779`, `0.819`, and `0.893`, respectively.

This explains why within-program learning can work at all, but it does not eliminate regime-specific inversion. In particular, transfer learned `p0` for heavy-tail programs even though the noiseless oracle-best-fixed diagnostic favored `p05`, `p1`, or `p2`.

## 7. Post-freeze limitation: reward scale can fingerprint regimes

A post-freeze analytic audit of the heavy-tail transformation found an important confound. The frozen heavy-tail effective noise multiplies tail draws by `5/sqrt(3.4)` outside the 10% tails. Numerical integration gives effective noise variance approximately `3.3949604537`, not `1`. With nominal `sigma=0.35`, the actual feedback noise floor is therefore about `3.3949604537*sigma^2`, while the frozen noisy reward subtracts only `sigma^2`.

This is consistent with the frozen design statement that heavy-tail inference incorrectly assumes Gaussian noise; it is not an implementation deviation and does not invalidate the frozen outcome. It does limit interpretation: scalar mean reward is partly a regime fingerprint caused by noise-floor undercorrection, not purely a measure of policy quality. A constant additive bias does not by itself change within-episode arm ranking, but it makes cross-program latent-component identification much easier and means the benchmark may measure regime fingerprinting rather than subtle policy-value learning.

The frozen control set did not include an ablation that uses the same regime fingerprint while choosing a fixed or random policy. Therefore the placebo PASS shows that stable semantic training matters relative to scrambled semantics, but does not isolate how much of the benefit comes from policy-specific learning versus regime classification.

## 8. Scientific interpretation

What the result supports:

1. Stable semantic cross-program training is measurably better than scrambled-training placebo in this exact benchmark.
2. The transfer controller can exploit repeated regime structure early in a new program.
3. The largest benefit occurs in misspecified-mean programs where a stable, large policy ordering exists.

What it does not establish:

1. practically meaningful superiority over within-program-only adaptation or fixed `p1`;
2. robust benefit across heavy-tail or low-noise correct regimes;
3. cumulative benefit after within-program adaptation has time to learn;
4. efficient use of training cost;
5. general cross-program research intelligence outside this narrow hidden-law environment;
6. question discovery, financial alpha, paper-trading readiness, or superintelligence.

## 9. Required next scientific step

Do not top up or rerun this validation. Do not tune the frozen MZIB-5 controller using this outcome. The appropriate next benchmark must redesign the task distribution rather than merely scale MZIB-5. It needs:

- positive-transfer, neutral, idiosyncratic, and adversarially similar program families;
- explicit noise-floor/regime-fingerprint ablations;
- selective transfer and negative-transfer safety estimands;
- strong fixed/simple/within-program controls;
- practical training-cost accounting;
- frozen power analysis and PASS/FAIL/INCONCLUSIVE rules before any validation root exists.

A draft design exists outside this repository in the session workspace and must be reviewed, frozen, and independently implemented before any MZIB-6 validation.
