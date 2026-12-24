# DEV-ST-VOI-1 — O2 Erratum (short, mentor-required)
## Corrects design_o2_margins.md and design_appendix_o1.md without rewriting history

E1 — Diversity masses. In z0 and z1 the strict positive and negative masses are
0.42 and 0.58 RESPECTIVELY; 0.42 is only the minimum of the two, not the mass
of both sides. The PASS verdicts for z0/z1 at ε = 0.05, m = 0.10 are unchanged.

E2 — Agreement-history monotonicity. The phrase "decreasing in r" about exact Δ
in agreement histories is incorrect. The exact relations are:

    Δ_agree(r)  = (−110 + 53r)/1160     — INCREASING in r
    Δ̂_H,agree(r) = (−110 − 64r)/1160    — decreasing in r

Verified algebraically: the true value of purchase in agreement histories RISES
with free-signal arrival probability (positive complementarity), while the hand
rule's estimate falls. The true value's maximum −57/1160 < 0, so both selectors
still skip purchase throughout the range; the earlier structural-mismatch
conclusion is unchanged. Registered: in this model the hand rule misestimates
even the SIGN of the value change across agreement histories — it treats
information as substitutable where it is in fact complementary, yet still acts
correctly, an instance of "right action for the wrong reason".

E3 — Measurability and mechanism. "Unmeasurable at practical margins" is
replaced by "confined to the ε band". The disagreement mass 7/50, the value
estimation error in z2/k1 of 7/200, the zero out-of-band disagreement mass, and
the regret 7/10000 are all exactly computable. ε is the significance margin for
Δ in a history — NOT a sanctioned regret margin and NOT a statistical detection
limit. In k=1 the error mechanism is neglecting residual value under imperfect
substitution; positive complementarity (increasing marginal message value)
occurs in agreement histories.

E4 — Content-substitution interpretation. The decomposition is confirmed:

    W_g = J_g + H_P,g      for the hand rule:  14/125 = 7/80 + 49/2000

W is NOT J alone: W is the content-substitution effect and can include
placebo-reliance harm. The verbal explanation in the earlier document is
corrected accordingly.

Scope clarifications (mentor verbatim): the cost-sensitivity analysis is valid
only within the decision-map stability region. C5 is accepted as the author's
report of observing approximate rounded C/B/G sums in three two-context
configurations — not independent verification of observation order nor final
hand-rule sums. VERIFIED refers only to reviewed analytical computations; no new
endorsement of certificate completeness or of two independent algorithmic
routes is issued.

The negative O2 outcome (O1 candidate INELIGIBLE — strict within-context
diversity failed in z2) is unchanged.
