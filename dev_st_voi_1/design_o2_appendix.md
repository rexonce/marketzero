# DEV-ST-VOI-1 — O2 Documentary Appendix: Corrections, Algebraic Verifications, and Candidate Ineligibility
## DOCUMENTARY CLOSEOUT ONLY — no new code, no parameter search, no execution

This appendix registers the mentor's O2 ruling (commit 7f7c810 reviewed) and
verifies the required algebra by hand. Nothing here modifies parameters,
proposes a new candidate, or executes anything.

## 1. Diversity policy — registered as a NEW design decision

The mentor selected **Position 1: strict within-context diversity**. For every
main context z, both requirements hold independently:

    P(Δ > +ε | z) ≥ m   and   P(Δ < −ε | z) ≥ m,   with ε = 0.05, m = 0.10

Registration of provenance: this policy was selected AFTER observing the O1
certificate outcomes. It is therefore registered as a NEW DESIGN DECISION made
with knowledge of the analytical results — not as a pre-frozen numerical
requirement. This is exactly the registration the mentor's rule requires.

## 2. Candidate ineligibility — registered

    O1_NUMERICAL_SPECIFICATION: CLOSED
    O2_DIVERSITY_POLICY: STRICT_WITHIN_EACH_MAIN_CONTEXT
    O1_CANDIDATE_ELIGIBILITY: INELIGIBLE
    REASON: STRICT_WITHIN_CONTEXT_DIVERSITY_FAILED_Z2
    AGGREGATE_B_OPPORTUNITY: SUFFICIENT

Verdict ledger preserved without conflation:

| certificate | verdict |
|---|---|
| core analytical computations | VERIFIED |
| aggregate net opportunity for δ_B | SUFFICIENT |
| diversity in z0 | PASS (mass 0.42 both sides at ε=0.05) |
| diversity in z1 | PASS (mass 0.42 both sides at ε=0.05) |
| diversity in z2 | FAIL (only positive Δ = 1/200 < ε) |
| strict whole-design diversity | FAIL |
| beyond-confidence claim possibility | DOES NOT EXIST in this model |
| candidate eligibility for power analysis | INELIGIBLE |

This is not an experiment failure — no experiment ran. It is the rejection of a
proposed design's eligibility BEFORE implementation resources were spent. z2,
weights, denominators, parameters and the exploratory-selection history are all
preserved unchanged.

## 3. Structural impossibility finding — verified algebraically by hand

The mentor reported that in this family (other parameters fixed), for k=1:

    Δ(r)  = 1/4 − 7r/20
    Δ̂_H(r) = 1/4 − 2r/5      (the hand rule's value estimate)

Algebraic verification:
- g* buys iff Δ > 0 ⟺ 1/4 > 7r/20 ⟺ r < 5/7 ≈ 0.714286 ✓
- g_H buys iff (1−r)(0.9−0.5) > c ⟺ 0.4(1−r) > 0.15 ⟺ 1−r > 3/8 ⟺ r < 5/8 = 0.625 ✓
  Check Δ̂_H at the boundary: Δ̂_H(5/8) = 1/4 − (2/5)(5/8) = 1/4 − 1/4 = 0 ✓ consistent.
- Divergence region: r ∈ [5/8, 5/7) — g* buys, g_H skips ✓
- In that whole region: Δ(r) ≤ Δ(5/8) = 1/4 − (7/20)(5/8) = 1/4 − 7/32 = 1/32,
  and Δ(r) > Δ(5/7) = 0. Hence 0 < Δ ≤ 1/32 = 0.03125 < 0.05 = ε ✓

In the agreement histories both selectors abstain for all r (negative Δ
throughout: at r=0 already −11/116 and decreasing in r) ✓.

**Consequence (verified):** in this family, NO context can simultaneously
exhibit the behavioral divergence of the two selectors AND satisfy the strict
positive-diversity requirement. The near-tie divergence cell necessarily lives
below the ε band. This is a structural property of the family, not a tunable
defect — and it means the single most scientifically interesting behavior of
the approximation (its complementarity error) is unmeasurable at practical
margins within this family. No new parameter search was performed; none is
proposed in this document.

## 4. Margin rulings — registered corrections

- δ_C = δ_W = δ_B = 0.01 are accepted AS THE VALUE CONTRACT OF THIS SYNTHETIC
  BENCHMARK ONLY — not as a universal boundary of practical perceptibility and
  not as a product of two converging independent justifications. The convergence
  claim in the O2 document is withdrawn.
- The cost-fragility anchor (c/15) is REJECTED and removed, per the mentor's
  counter-analysis: for two policies with fixed decision maps,
  D(c+t) = D(c) − t(ρ₁−ρ₂); in C and W the direct cost-change effect is zero
  (equal purchase counts), and for B_H near the current price,
  B_H(c+t) = 173/6000 + (4/75)t — a benign linear sensitivity, not fragility.
  Net benefit is therefore NOT inherently fragile at small scales in this
  design, and the fragility justification is hereby deleted.
- ε = 0.05 is accepted as a CONTRACTUAL tension band, not as a derived fact
  about cost misspecification.
- m = 0.10 is accepted as minimum design coverage; the claim that mass below
  ten percent cannot be valuable is withdrawn.
- Exact figures registered: C_H = 7987/200000 = 0.039935 exactly; the
  environment-insufficiency threshold is δ_B ≥ 443/15000 exactly (G =
  0.0295333…, and the rounded 0.02953 is strictly less than G and must never
  substitute in the decision rule). All decision-relevant comparisons are made
  before rounding.

## 5. The W−B relationship — verified algebraically and registered

Under the stated assumptions (placebo creates no additional legal information;
the continuation is optimal Bayesian without it), the mentor's decomposition:

    W_g − B_g = c·ρ_g + H_P + Σ_z w_z·[μ_z]_+   ≥ 0

Verification of the components in this model: purchases cost c·ρ_g in both I
and P arms; in the placebo arm the content carries no information, so the
utility difference between real and placebo purchases equals the information
value received in I; H_P ≥ 0 because acting on non-information cannot outperform
the optimal continuation that ignores it. Combined with the previously verified
C_g − B_g = max(μ,0) − ρμ ≥ 0 (per context), the joint implication:

    B_g ≤ min(C_g, W_g)

Registered consequence: with equal margins δ = 0.01, population-level
superiority of B IMPLIES population-level superiority of both C and W. The
three measures still answer three different scientific questions and all tests
and controls remain in place — but they must never be presented as three
independent witnesses to agent capability. This registration applies to the
frozen-protocol interpretation sections in any future document.

## 6. Equivalence-margin ruling — registered

The general ±0.01 equivalence margin is NOT accepted. Minimum benefit required
to accept a capability is not necessarily equal to the maximum tolerable loss
for substituting one policy with another; comparison-specific justification is
required (e.g., a one-sided non-inferiority frame may suit "how much of optimal
value does the hand rule lose" better than two-sided equivalence). Until such
justification exists, comparisons against g* and simple rules remain
DIAGNOSTIC only.

## 7. C5 completion — honest registration of what was seen before final selection

Registered honestly: before adopting the final 3-state parameter set, the
following outputs HAD been observed: (1) the full Δ table for the r1=0.9
configuration; (2) the per-r scan of Δ, g_H and g* across the r-grid in
`gh_scan.py` including the divergence at r=0.7; (3) weighted C/B/G totals for
the r ∈ {0.9, 0.5, 0.7} single-z1-variant configurations in `cbg_analysis.py`.
The final adoption of the 3-state model therefore occurred with knowledge of
approximate magnitudes of C/B/G. Whether this knowledge influenced the choice
of equal weights or the three selected r values beyond the already-registered
exploratory selection of 0.7 cannot be evidenced either way — registered as
UNKNOWN, per the mentor's instruction. The mathematical certificate's
independence from agent performance is unaffected (the certificate describes
the model, not the selector's success), but the selection provenance is now
accurately documented as partially outcome-informed.

## 8. Status

O2 documentary closeout complete pending mentor confirmation. O3 BLOCKED. No
new candidate is proposed here; the direction of the next design is the
mentor's independent decision after this closeout. DEV-ST-ID-v2 STOP; FMRB4
INCONCLUSIVE.
