# DEV-ST-VOI-1 — O2: Scientific Margins and Acceptance Criteria
## DESIGN DOCUMENT — not frozen, no execution authorized

Status: O2 draft for mentor review. O1 is numerically closed (candidate model
parameters fixed: p0=0.70, q=0.90, qf=0.85, c=0.15, r ∈ {0, 0.5, 0.7} equal
thirds). This document defines what magnitude of benefit is scientifically
worthwhile — with justification independent of any selector's observed or
computable performance. No margin is a percentage of g_H's performance; none is
chosen to make acceptance possible. Where no independent justification exists,
the item is explicitly left OPEN.

## 0. Documentation corrections applied with this document (mentor-required)

C1. W = 14/125, J = 7/80, H_P = 49/2000 are registered as ALGEBRAIC-DERIVATION
    results (mentor's independent algebra, cross-verified against the exact
    collapse mechanism), NOT as verified aggregated output of
    `o1_placebo_exact.py` — that file ends at line 78 without aggregating
    W_num/J_num/HP_num. The discrepancy between algebraic values and what the
    files actually compute is explicitly registered here.
C2. `o1_exact_fractions.py` is independent CODE (separate exact-fraction
    implementation) but itself does not compute weighted C/B/G; the two
    algorithmic routes required by draft §6 (complete-world enumeration vs
    Bayesian recursion over histories) are not yet both established as verified
    implementations. Code independence ≠ algorithmic independence — registered.
C3. This appendix and the O1 appendix take precedence over corrected earlier
    phrases; historical documents are not rewritten. Occurrences of "frozen
    model" are superseded by "candidate model" — the model is NOT frozen.
C4. The phrase suggesting attention to future information is harmful is
    corrected in scope: the error stems from g_H's specific linear approximation
    in using r (treating the free signal as a full substitute in proportion to
    arrival probability), NOT from any inherent harm of access to future
    information. Access to more structure cannot harm an optimal decision-maker;
    it harmed only the approximate rule.
C5. Exploratory-selection provenance detail: `cbg_analysis.py` was used to
    compare r ∈ {0.9, 0.5, 0.7} context configurations AFTER gh_scan.py
    identified the divergence region; the exact order of observation is:
    (1) r1=0.9 no-divergence finding, (2) deliberate scan for divergence,
    (3) adoption of the 3-state model including 0.7. Registered as exploratory
    design; mathematical certificate independence from agent performance is
    unaffected, but selection provenance is not agent-independent.

## O2-A. Value unit and minimum scientifically worthwhile effect

Unit: expected utility per receiver across the target population, where 1.0 =
always-correct and the information price c = 0.15. Interpretation anchor: an
expected utility increase of 0.01 is one additional correct decision per 100
decisions.

**Independent justification framework** — two anchors that do not reference any
selector:

Anchor 1 (decision-theoretic significance): in binary correctness tasks, an
effect of one correct decision per 100 (0.01) is the conventional boundary of
practical perceptibility — below it, the effect is smaller than the impact of
trivially small model misspecifications and cannot ground scientific claims
about decision quality.

Anchor 2 (cost-fragility): any net benefit smaller than a small fraction of the
information price itself is fragile: a perturbation of the cost of that order
would reverse sign. Since real costs are never known exactly, benefits below
roughly c/15 ≈ 0.01 cannot be robustly attributed.

Both anchors independently point to the same order of magnitude (~0.01). This
convergence is the justification — not the performance of any selector.

## O2-B. ε, minimum mass m, and the level of the diversity requirement

**ε — meaningful purchase-value difference.** Proposal: ε = c/3 = 0.05.
Justification independent of outcomes: if |Δ| < c/3, then a one-third error in
specifying the information cost reverses the optimal decision. Decisions within
that band are definitionally near-tie: their sign is not robust to the cost
uncertainty any real instantiation would carry. This justification references
only the price parameter, not any computed outcome.

**m — minimum mass.** Proposal: m = 0.10. Justification: a history class
carrying less than 10% of a context's mass cannot drive allocation quality;
requiring both signs at ≥10% mass ensures the adaptive mechanism genuinely faces
both buy-worthy and buy-unworthy situations within that context. (Registered
fact: the maximum achievable in this model is 21/50 = 0.42, so m = 0.10 is
satisfiable in z0/z1 but irrelevant in z2 at this ε.)

**Level of the requirement — a genuine design decision, presented honestly.**
Two coherent positions exist:

Position 1 (strict): require both signs at mass ≥ m within EVERY main context at
ε = 0.05. Consequence: the current candidate FAILS (z2 has no positive Δ beyond
1/200) and must be rejected or redesigned.

Position 2 (mixture-level): require both signs at mass ≥ m in the main-context
mixture weighted appropriately, with per-context certificates reported
transparently, explicitly designating z2 as a near-tie regime whose positive
cell (Δ = 1/200) is below ε. Justification independent of making the model
pass: the selector optimizes over the mixture of contexts, not within each
context separately; what the experiment's validity requires is that both signs
occur robustly in the population the selector actually faces. z0 and z1
(combined weight 2/3) each independently satisfy the strict requirement. z2's
certificate failure is preserved and visible, not renamed away.

Registration obligation (mentor rule): since this choice is being made AFTER
seeing the certificate outcomes, whichever is adopted must be recorded as a new
design decision with its justification — not retrofitted silently. This document
itself constitutes that registration. The mentor's ruling is requested: the
strict position is scientifically cleaner and we are prepared to report model
rejection if it is adopted; the mixture position is defensible but weaker.
**No preference is expressed here to avoid biasing the ruling.**

## O2-C. δ_C — scientific margin for allocation value

Proposal: δ_C = 0.01. Justification: C measures the value of binding purchase
decisions to episode history at equal resources. One extra correct decision per
100 decisions is the minimum at which an allocation mechanism is scientifically
distinguishable from noise-level bookkeeping (Anchor 1, O2-A). Registered fact
(not a justification): C_H = 0.03993 exceeds this; if a future selector fails
it, the verdict is failure — the margin is not negotiable downward.

## O2-D. δ_W — scientific margin for content substitution

Proposal: δ_W = 0.01 with the same Anchor-1 justification: if replacing real
messages with placebo changes outcomes by less than one correct decision per
100, the message content is not meaningfully operative in the experiment and no
information-use claim can attach to the mechanism. This margin is explicitly
NOT a net-information-profit margin: W conflates information value with
placebo-reliance harm; both components are reported separately as diagnostics.

## O2-E. δ_B — scientific margin for net practical benefit

Proposal: δ_B = 0.01 (Anchor 1 + Anchor 2 convergence).

**Hard mathematical constraint, registered**: B_g ≤ G = 443/15000 ≈ 0.02953 for
every legal selector in this environment. Therefore δ_B < G is a feasibility
necessity — but this does NOT license lowering δ_B below its independent
justification. If the mentors or reviewers judge 0.01 too lenient for a net
practical-benefit claim and raise it to ≥ 0.02953, then NO legal selector can
pass in this environment, and the correct report is INSUFFICIENT ENVIRONMENT
OPPORTUNITY — not a lowered margin. Increasing N never fixes this. Registered
verbatim as a protocol rule.

## O2-F. Equivalence margins and boundary rules

Three distinct concepts, three distinct rules:

1. **Failure to demonstrate superiority** — CI for the difference includes or
   lies below the margin: inconclusive or rejected per the layered rules.
2. **Demonstrated practical equivalence** — the WHOLE CI lies inside a
   two-sided equivalence margin. Proposal: ±0.01 (same Anchor-1 scale: effects
   below perceptibility cannot count as meaningfully different). Justification
   independent of outcomes.
3. **Demonstrated behavioral identity** — requires exact agreement of decision
   maps on the support, a structural property, NOT establishable by utility
   equivalence. The current model is the analytic example: g_H and a
   confidence-only rule differ behaviorally in z2/k1 while their expected
   values differ by only 7/10000.

Boundary rule: CI touching a margin boundary exactly is INCONCLUSIVE, never
PASS. For multiplicity, IUT applies to the composite claim as registered in
v0.3 §8; any secondary claims use Holm — details in O6.

## Open items explicitly left open

- Whether Position 1 or Position 2 governs the diversity requirement (mentor
  ruling requested — section O2-B).
- Whether 0.01 is the right perceptibility scale for THIS experiment's
  audience, or whether the mentor requires a stricter floor — if stricter and
  it exceeds G for δ_B, environment-insufficiency reporting applies instead of
  relaxation.
- Equivalence margins for comparisons involving g* and simple rules — same
  scale proposed but not justified beyond Anchor 1; mentor scrutiny requested.

## Status

O2 submitted for review. No N, no freeze, no implementation, no simulation, no
pilot, no official execution. DEV-ST-ID-v2 STOP; FMRB4 INCONCLUSIVE.
