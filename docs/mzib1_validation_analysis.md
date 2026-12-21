# MZIB-1 official validation analysis

**Protocol:** `MZIB1-CRPL-SCIENCE-v1.0`  
**Preregistration SHA256:** `934ee415ea0cd2e7f684e35200ad2aa394251a18365f6d8cf037172220f0b5bb`  
**Validation root commitment:** `622d67999ed03dc318f21376e3b03cbcdc96e838401aa7b7126cec295dc397d4`  
**Official decision:** **INCONCLUSIVE**

## 1. Frozen primary result

The preregistered final-quarter contrast was

```text
D = uniform_random_error - meta_epsilon_error
```

with positive values favoring `meta_epsilon` and practical margin `delta = 0.005`.

Observed bootstrap result over 64 independent validation programs:

| contrast | mean | 95% bootstrap interval | frozen interpretation |
|---|---:|---:|---|
| `uniform - meta`, final quarter | `0.0064144299` | `[0.0044664875, 0.0082285374]` | **INCONCLUSIVE** |

The PASS rule required the lower bound to exceed `0.005`; it did not. The FAIL rule required the upper bound to be below `0.005`; it also did not. Therefore the exact frozen outcome is INCONCLUSIVE. It is neither confirmation of the practical learning target nor evidence of zero effect, harm, or equivalence.

## 2. Controller outcomes

Final-quarter mean final noisy normalized RMSE:

| controller | final-quarter error | cumulative mean regret |
|---|---:|---:|
| `oracle_best_fixed` | `0.1410402371` | `0.0` |
| `meta_epsilon` | `0.1454345005` | `0.0062853758` |
| `sweep_then_greedy` | `0.1476116353` | `0.0073619353` |
| `fixed_label0` | `0.1504327240` | `0.0094576914` |
| `uniform_random` | `0.1518489304` | `0.0107277001` |

The non-deployable oracle fixed policy was `geometry_only`. Fixed-policy final-quarter errors were:

| semantic policy | final-quarter error |
|---|---:|
| `geometry_only` | `0.1410402371` |
| `hybrid_original` | `0.1534852807` |
| `fixed_diversity` | `0.1608407238` |

## 3. Secondary and descriptive results

The oracle-ceiling gap was not tested confirmatorily because the primary endpoint did not PASS:

| contrast | mean | 95% bootstrap interval | status |
|---|---:|---:|---|
| `meta - oracle`, final quarter | `0.0043942633` | `[0.0027920314, 0.0061695387]` | `NOT_TESTED_CONFIRMATORILY` |

Descriptive comparison against the strong simple learning ablation:

| contrast | mean | 95% bootstrap interval | interpretation |
|---|---:|---:|---|
| `sweep_then_greedy - meta`, final quarter | `0.0021771348` | `[0.0001414871, 0.0042455577]` | descriptively favors `meta_epsilon` |
| `sweep_then_greedy - meta`, cumulative | `0.0010765595` | `[-0.0003241361, 0.0024762868]` | cumulative comparison inconclusive |

Final-quarter oracle-policy pick fractions:

| controller | fraction selecting oracle policy |
|---|---:|
| `oracle_best_fixed` | `1.0` |
| `meta_epsilon` | `0.6751302083` |
| `sweep_then_greedy` | `0.5579427083` |
| `fixed_label0` | `0.40625` |
| `uniform_random` | `0.33203125` |

Mean regret by episode quartile:

| episodes | `meta_epsilon` | `sweep_then_greedy` | `uniform_random` |
|---|---:|---:|---:|
| 0–23 | `0.0087721237` | `0.0086676109` | `0.0099164213` |
| 24–47 | `0.0066548009` | `0.0069368744` | `0.0111912426` |
| 48–71 | `0.0053203152` | `0.0072718576` | `0.0109944433` |
| 72–95 | `0.0043942633` | `0.0065713981` | `0.0108086933` |

These trajectories are descriptive evidence of adaptation: `meta_epsilon` regret decreases across the program and remains below the non-oracle controls late. They do not convert the frozen primary result into PASS.

## 4. Post-hoc distributional description

The following calculations are explicitly post hoc and descriptive; they were not part of the confirmatory decision rule and must not be used to retune MZIB-1.

Across the 64 program-level final-quarter `uniform - meta` contrasts:

| statistic | value |
|---|---:|
| mean | `0.0064144299` |
| program-level SD | `0.0076823591` |
| median | `0.0084424431` |
| 10% quantile | `-0.0032813528` |
| 90% quantile | `0.0144084516` |
| positive programs | `53/64` |
| programs above `0.005` | `44/64` |
| negative programs | `11/64` |

The corresponding noiseless normalized-RMSE contrast had mean `0.0089745094`, median `0.0118086724`, and was positive in `53/64` programs. This is directionally consistent with the noisy primary endpoint but remains descriptive.

A post-hoc initial-sweep audit found that the best initial-sweep policy was approximately uniformly distributed across the three semantic policies (`fixed_diversity` 25 programs, `geometry_only` 22, `hybrid_original` 17). Final-quarter selection of the initially best label was lower for `meta_epsilon` (`0.4355`) than for `sweep_then_greedy` (`0.5423`), while final-quarter oracle selection was higher for `meta_epsilon` (`0.6751` versus `0.5579`). This is consistent with continued exploration helping escape noisy or family-confounded initial sweep outcomes, but it is not confirmatory evidence.

## 5. Validity and replay verification

Independent replay of the compressed evidence exactly reproduced the official analysis object, including controller rows, bootstrap matrix digest, decision, contrasts, and artifact hashes.

Artifact manifest:

| artifact | bytes | SHA256 |
|---|---:|---|
| `results/mzib1_validation/mzib1_validation_v10_official_initial_evidence.jsonl.gz` | `11020441` compressed | `75ed3ed003325a2c45117d13ca9f81c5a5b604e8924b662123097c63abe07fb4` |
| evidence decompressed payload | `49864008` raw | `d0713e9f229e38d6d459340d483944ba93075e3214466f5c69780e3f84080ead` |
| `results/mzib1_validation/mzib1_validation_v10_official_initial_analysis.json` | `6230` | `f6d4c2760defb7f43eb3848a820a05714051c000bc1b9c4a25ad8c54fa3e3229` |
| `results/mzib1_validation/mzib1_validation_v10_official_initial_replay.json` | `978` | `733830c5e883d1cb005e4d86fa80c51a74b69b4c41690621583af761f261a4f2` |

Replay facts:

- `policy_rows`: `18432`
- `controller_rows`: `30720`
- bootstrap shape: `(20000, 64)`
- bootstrap matrix SHA256: `4d082114f9cce3ed74395e66a03fd3493875875055f2ee9a3d76807f98736e10`
- canonical replay digest: `7e0c32a9e2ee59f74aebeb92a9e3a8d613daf56dd999f0b9898136f76b19c198`
- exact replay: **true**
- wall time at payload serialization: `3306.023746254` seconds, below the three-hour cap
- compressed evidence plus analysis sidecars: `11022631` bytes, below the 100 MiB cap

## 6. Scientific interpretation

### What this outcome establishes

The experiment provides descriptive evidence that scalar terminal feedback can influence future research-policy selection in this stationary synthetic menu: late-program regret falls, oracle-policy selection rises, and `meta_epsilon` is descriptively better than both outcome-blind uniform selection and the simple sweep-then-greedy ablation in the final quarter.

### What it does not establish

The frozen practical target is not confirmed. The result does not establish:

- a practically meaningful cross-episode research-policy-learning advantage;
- superiority of `meta_epsilon` to all simple controls;
- near-oracle convergence;
- learned improvement of low-level acquisition algorithms;
- contextual or nonstationary research-policy learning;
- cumulative cross-program meta-learning;
- open-ended scientific-question discovery;
- financial alpha, paper-trading readiness, or superintelligence.

The INCONCLUSIVE result also does not falsify cross-episode learning in general. It means this controller, feedback channel, horizon, environment distribution, independence-unit count, and margin did not meet the frozen decision threshold.

## 7. Design limitations exposed by this validation

1. **Stationary dominant-menu limitation.** `geometry_only` is globally dominant across the validation distribution. Even a PASS would have shown only learning to exploit a stationary menu, not adaptive research reasoning in heterogeneous environments.
2. **Initial-sweep confounding.** Episodes 0–2 are different world families in randomized order. Initial label rewards are therefore not family-matched, making `sweep_then_greedy` a useful but imperfect minimal-learning control.
3. **Within-program rather than lifetime transfer.** Controllers reset every program and semantic labels are re-permuted. The benchmark tests within-program cross-episode adaptation, not cumulative improvement across a lifetime of research programs.
4. **Terminal scalar feedback only.** The controller sees only final episode error, not rich diagnostic evidence about why a policy failed.
5. **No context or nonstationarity.** The benchmark does not test whether the controller can use episode context, detect regime changes, or decide when past experience is irrelevant.
6. **No question discovery.** All scientific questions and policy menu items are specified in advance.

## 8. Frozen consequence for the research loop

No MZIB-1 top-up validation is permitted from this outcome. The next benchmark must be a new preregistered design with a distinct scientific question. The appropriate next direction is not merely increasing the number of programs on the same stationary menu. It should test at least one of:

- family-matched or otherwise less confounded initial learning;
- heterogeneous latent environments in which no single policy is universally dominant;
- contextual research-policy selection;
- nonstationary or drifting policy effectiveness;
- train-program/validation-program transfer with a frozen meta-controller;
- richer feedback than terminal scalar error.

Any such design must include worlds where simple fixed methods are genuinely correct, so the benchmark is not redesigned merely to make adaptive methods win.

## 9. Bottom line

**MZIB-1 official validation is INCONCLUSIVE.** The point estimate favors `meta_epsilon`, and multiple descriptive diagnostics are consistent with real within-program adaptation. However, the lower confidence bound did not cross the frozen practical margin, the strong-simple-control comparison is descriptive rather than confirmatory, and oracle convergence was not tested. MarketZero therefore has evidence motivating a harder and better-controlled research-policy-learning benchmark, but not confirmed level-3 research intelligence.
