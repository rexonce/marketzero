# DEV-ST-VOI-1 — O1 Closing Appendix: Answers to the Mentor's Eight Points
## DESIGN ANALYSIS ONLY — not a frozen protocol, not experiment execution

This appendix answers the eight required clarifications from the mentor's review
of O1 (commit 951da49). All quantities are exact fractions computed by an
independent algebraic implementation (`o1_exact_fractions.py`,
`o1_placebo_exact.py`); no float rounding occurs before any decision.

## 1. Public contract and conditional independence (point 1)

In this candidate, the public contract `x` IS the channel state z (plus the
fixed tariff/quality description shared by all contexts). Members of each pair
are independent conditional on z: their truths, signal outcomes, free-signal
arrivals and outcomes, and message/placebo realizations are independent draws
from the same z-conditional generative law. The pairing matches on z only;
histories are not matched. This is now explicitly registered.

## 2. The beyond-confidence limitation — REGISTERED IN CLAIM SCOPE (point 2)

Exact demonstration: in the current model, Δ > 0 holds exactly in the cells
(z, k=1) for all three z, and Δ < 0 in all agreement cells:

    Δ(z0,k1) = +1/4     Δ(z1,k1) = +3/40    Δ(z2,k1) = +1/200   (all positive)
    Δ(z,k∈{0,2}) = −11/116, −167/2320, −729/11600               (all negative)

Therefore the exact legal selector is `g* = 1{k = 1}` — a function ONLY of
current confidence (posterior agreement), entirely ignoring the future
information structure r. The arrival probability changes the MAGNITUDE of Δ
(from +0.25 down to +0.005) but never its SIGN. Hence:

    G_beyond-confidence = 0  — REGISTERED.

Interpretation, recorded verbatim in the claim scope: this model can measure
quality of information allocation relative to equal-resource controls, but it
CANNOT provide evidence for decision-making beyond current confidence, because
in it the optimal purchase decision is a pure confidence function. Ironically,
in this model the hand rule's sensitivity to r is exactly where its only error
lives: attention to future information structure is harmful here, not helpful.
A future design that wants beyond-confidence evidence needs sign-flipping
dependence of the optimal decision on the future information structure — a
redesign decision, not a post-hoc patch.

## 3. Gross vs net value correction and the complementarity finding (point 3)

Correction accepted and registered: in z2/k1, gross message value without free
information V0 = 0.4; marginal gross value given free-signal arrival V1 = 0.05;
expected gross 0.3(0.4)+0.7(0.05) = 0.155; net 0.155 − 0.15 = +0.005. The
hand estimate is 0.3(0.4) − 0.15 = −0.03; exact approximation error
Δ* − Δ̂_H = 0.035. The gross-value reduction is 61.25%, NOT 98% — the 98%
figure referred to net-value collapse (0.25 → 0.005) and was mislabeled in the
O1 report. Corrected.

Independent analytic finding, now registered: in the agreement class,
complementarity is positive — V0 ≈ 0.05517 while V1 ≈ 0.10086: arrival of free
information INCREASES the marginal value of the purchased message, though not
enough to flip the purchase decision. The model therefore contains both
substitution (k=1 histories) and complementarity (agreement histories) of
information, but neither currently flips the optimal decision sign in a way
that depends on r.

## 4. Parameter-selection timeline — honest registration (point 4)

Exploratory design is hereby honestly registered, not disguised:

1. The initial scan used r1 = 0.9 (no divergence anywhere; g_H ≡ g* on full
   support).
2. `gh_scan.py` was then written DELIBERATELY to search for natural divergence
   of the two rules across the r-grid. It found the unique grid point r = 0.7
   inside the divergence region [5/8, 5/7) ≈ [0.625, 0.714).
3. The 3-state model then adopted r ∈ {0.0, 0.5, 0.7} with z2 = 0.7 chosen
   BECAUSE it lies in that region.

Therefore z2 is exploratory design informed by agent behavior — not an
agent-independent selection. Per the mentor's framing this is not forbidden,
but it must not be presented as independent. Consequence for interpretation:
the existence of a near-tie cell in z2 is partly a result of searching for one;
the magnitudes and all exact values remain properties of the frozen model, but
the design provenance is now accurately documented. Parameters were NOT tuned
to maximize agent failure beyond selecting a region where the approximation
naturally errs; no re-tuning after seeing performance has occurred or will
occur.

## 5. Independent computation routes — now actually implemented (point 5)

The original claim was unsupported: `o1_final.py` reused `exact_final_acc` from
`enumerate_candidate.py`, and `acc_after_signals` was dead incomplete code. The
claim is now limited and then properly satisfied: `o1_exact_fractions.py` is a
genuinely independent exact implementation (fractions only, algebraic
enumeration over complete world states, no shared code path with the float
version). All Δ values confirmed exactly:

    Δ(z0,k1) = +1/4      Δ(z1,k1) = +3/40      Δ(z2,k1) = +1/200
    Δ(z0,agree) = −11/116   Δ(z1,agree) = −167/2320   Δ(z2,agree) = −729/11600

## 6. Completed exact certificate (point 6)

Exact weighted quantities (context weights 1/3 each; per-context values first,
then aggregated — never the reverse):

| quantity | exact | decimal |
|---|---|---|
| μ[z0] | 1/20 | +0.05000 |
| μ[z1] | −41/4000 | −0.01025 |
| μ[z2] | −687/20000 | −0.03435 |
| G = B* (weighted) | 443/15000 | 0.02953 |
| C* (weighted) | 11361/250000 | 0.04544 |
| C* − G | 11933/750000 | 0.01591 |
| B_H (weighted) | 173/6000 | 0.02883 |
| C_H (weighted) | 7987/200000 | 0.03993 |
| regret B* − B_H | 7/10000 | 0.00070 |
| buy rate g* | 21/50 | 0.42 |
| buy rate g_H | 7/25 | 0.28 |
| W (content substitution) | 14/125 | 0.112 |

Regret decomposition: g_H makes exactly one error type — a MISSED purchase at
z2/k1 (Δ = +1/200, cell weighted mass 7/50·... precisely 1/3 × 21/50 = 0.14);
no overbuy errors exist anywhere in the support. Value-weighted loss 7/10000.

Placebo content control — exact mechanism discovered and cross-verified with
the mentor's algebra: in purchase cells (k=1, posterior 1/2) the placebo
predictive marginal is uniform, and because the believed message accuracy (0.9)
exceeds the free-signal accuracy (0.85), on any disagreement the agent follows
the message. Since agreement decisions equal the message direction too, the
post-purchase decision becomes a PURE FUNCTION of the placebo message — an
exact collapse: actual accuracy = 1/2 exactly, destroying even the free-signal
value the agent would have had without purchase. Hence W = 14/125 = 0.112
exactly, matching the mentor's independent algebraic reconstruction. The
placebo-reliance harm in these cells is total with respect to the free signal,
not partial.

## 7. Wording correction (point 7)

"Empirical confirmation" replaced by **analytical demonstration** throughout:
the separation C* > G is an exact algebraic fact of this model (C* − G =
11933/750000 > 0), not an empirical finding.

## 8. Power-analysis correction (point 8)

Registered: the yoked contrast variance depends on the VALUE DIFFERENCE of both
members, not only on purchase cells. Same-decision pairs contribute D ≡ 0
exactly, but mixed-decision pairs involve R₁ − R₂ across all histories,
including non-purchase cells through the swapped allocation. The power analysis
in O3 will use the full distribution of D = (g₁−g₂)(R₁−R₂)/2 over all cell
combinations — including the fact that g_H's lower purchase rate (0.28 vs 0.42)
changes the pair-type distribution relative to g*.

## 9. Remaining status

O1 remains open pending mentor judgment of this appendix. O2 may be drafted in
parallel with independent margin justification, but no margin may be chosen to
ensure agent acceptance. No freeze, implementation, simulation, pilot or
official execution is authorized. DEV-ST-ID-v2 remains STOP; FMRB4 remains
INCONCLUSIVE.
