# MZIB-0 first result — partial positive, benchmark not passed

Official artifacts: the immutable initial run `results/mzib/mzib0_hidden_law_official_v0_report.md` and the schema-corrected rerun `results/mzib/mzib0_hidden_law_official_v0_scored_report.md`, both with preregistration SHA256 `07034b00eaf73c96456105186654d90774339193e4d0ee1a62b9d68c9bb1fad4`.

## Verdict

MZIB-0 is a **negative result under its frozen all-pass acceptance rule**. It is also a useful partial positive:

- Active evidence selection beat random probing on mean post-lock normalized RMSE (mean prediction score 0.8469 vs 0.8071) and won 94.4% of paired non-null seeds against random.
- Active evidence selection also beat fixed diversity slightly on mean post-lock normalized RMSE (0.1531 vs 0.1589; prediction score 0.8469 vs 0.8411) and won 59.7% of paired non-null seeds.
- Null-world false-claim rate was zero for all agents under the frozen confidence rule.
- The benchmark failed because fixed diversity reached the target in fewer median queries than active evidence selection (12 vs 16), especially in interaction-only worlds.

## Interpretation

This is evidence that adaptive selection can improve final post-lock prediction versus random and modestly versus space filling, but the current acquisition rule is not yet a superior scientific experimenter under strict sample-efficiency scoring. A plausible mechanism is that posterior-variance/disagreement acquisition spends early queries on high-uncertainty boundary regions, while fixed maximin coverage covers interaction structure sooner. This is an inference, not yet a proven causal explanation.

## Scientific consequence

The correct response is not to tune the same benchmark ex post and claim success. The next step must be a separately frozen MZIB-0.1 amendment that tests a specific mechanism hypothesis, for example that early space-filling initialization plus delayed adaptive acquisition improves sample efficiency without increasing null false claims.

## Non-claims

- This is not market alpha.
- This is not superintelligence.
- This does not show that active learning is generally superior.
- It does show that the benchmark can falsify a plausible intelligence mechanism instead of merely producing activity.
