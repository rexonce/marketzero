# DEV-ST-VOI-1 — Adaptive Value of Information
## Pre-registration DRAFT v0.3 (NOT FROZEN — incorporates mentor review of v0.2, commit d7daa35)

Status: DRAFT. Nothing here is binding until the frozen preregistration supersedes
it. No implementation, simulation, pilot or execution is authorized by this draft.
v0.3 applies all sixteen required corrections from the mentor's independent
scientific review of v0.2.

## 1. Objective

Target question: can a pre-specified hand-crafted deterministic rule `g_H` —
with fixed inputs and parameters, WITHOUT access to the Δ table, the exact
selection solver, or reference outputs — allocate purchases based on the legal
prefix better than an equal-cost swap (yoked) control?

A net-benefit claim over the best public-only rule is an additional, separately
gated condition. The goal is NOT discovery or learning of the rule.

## 2. Roles (locked by mentor Q7)

- **Primary selector `g_H`**: deterministic hand-crafted approximation; fixed
  inputs/parameters. Environment-acceptance criteria and the rule are specified
  before any execution; the environment is NEVER accepted using `g_H`
  performance, and the rule or weights are never changed to make it win.
  No fallback to `g*` after failure — PROHIBITED.
- **Reference `g* = 1{Δ_I* > 0}`**: exact legal selector with ties broken toward
  skip; used ONLY for the opportunity certificate, reference calibration and
  gap analysis. It is the optimal selector in the informative channel, not in
  placebo.
- **Continuation `f = f_I*`**: exact Bayesian continuation optimal for the real
  message model, defined on both forced branches (buy and skip) for ALL
  supported histories. The SAME function executes in I and P, A and Y, with no
  belief change about channel type. Applied decisions are interventions, not
  observations about truth. Off-natural-path histories and histories possible
  in P but impossible in I must have pre-specified rules; common support is
  preferred.
- `f` inherits no private state or unapplied proposals from `g`. Since `g` is
  deterministic, its proposal is reconstructible from `(x,h)` — but absence of
  intervention flags alone does not guarantee blinding; `f` is defined directly
  on legal belief and applied action, with no "was my proposal swapped?" branch.
  In Y, only the outcome of the receiver's action is visible; no metadata from
  the sender is delivered.

### 2.1 Candidate hand-crafted rule (binary model, single final answer, timely purchase)

`p_h` = posterior probability of the more likely answer; `q` = symmetric message
accuracy conditionally independent given truth; `r_h` = legal probability of
receiving a designated free signal before the answer; `c` = price. Assuming the
purchase does not displace a rewarded action and free-signal arrival is
unaffected by purchase:

    buy  iff  (1 − r_h) · [q − p_h]_+  >  c

This rule treats any arriving free signal as a full substitute for purchase, so
it approximates evidence complementarity even when `f` combines everything
exactly. It is a simple free-feedback-sensitive rule, not evidence of planning.
If late purchase delivery is possible, the proposed choice is skip. After
observing the disagreement structure, the rule must NOT be deliberately degraded.

### 2.2 Behavioral equivalence controls

Report separately: the disagreement mass `P(g_H ≠ g*)`, the away-from-tie
disagreement mass, and the value-weighted loss `E[|Δ|·1{g_H ≠ g*}]`. If the two
rules agree on the whole support, an implementation difference is not a
behavioral difference. Differences only at ties preserve value but can change
purchase rates and even the yoked contrast.

## 3. Formal separation of C, B, G (REQUIRED correction)

Within fixed public context `x`, with `g` the purchase indicator, `Δ` the
expected net value of purchase vs skip under the same continuation in I,
`ρ = E[g|x]`, `μ = E[Δ|x]`, and i.i.d. paired members where the sender's decision
affects only through the applied action:

    A-I = E[Q_skip] + E[gΔ]
    Y-I = E[Q_skip] + ρμ
    C_g = E[A-I − Y-I] = Cov(g, Δ)                (allocation measure)
    B_g = E[gΔ] − max(μ, 0)                       (net benefit over best x-only)
    G   = E[max(Δ,0)] − max(μ,0)                  (best achievable B)
    G − B_g = E[|Δ| · 1{g ≠ g*}]
    C_g − B_g = max(μ,0) − ρμ ≥ 0

Consequences (recorded verbatim in the protocol):
- `B_g ≤ G` and `B_g ≤ C_g`; NOT necessarily `C_g ≤ G`.
- For the exact selector `B_* = G`, but `C_*` is generally not G — even `g*`
  does not maximize C: maximizing C alone yields the rule `Δ > μ`, not `Δ > 0`.
  C is an allocation measure, NOT a purchase-optimality measure.
- Compute all quantities per-x first, then aggregate with fixed target weights.
  The best-public-only max lives inside the per-x sum; unconditional aggregate
  covariance can mistake response to tariff for response to the prefix.
- The opportunity certificate compares G against the **B** margin, not as a
  target or ceiling for C. Rejecting an environment for insufficient G is valid
  for the composite claim and does not imply C = 0.
- Agent-independent witness: `G = min(E[Δ_+], E[(−Δ)_+])`; thus minimum mass m
  on both sides of ±ε gives the bound `G ≥ mε`.

## 4. F5 placebo logic corrected (BLOCKING correction)

Analytic counterexample recorded in the protocol: in the binary model with
initial accuracies p ∈ {0.55, 0.80} (equal weights, p observed in prefix),
q = 0.90, c = 0.15:
- In I, net purchase values are +0.20 and −0.05; `g*` buys only in the first.
  μ = 0.075, ρ = 0.5, hence C_I = 0.0625 while B_* = G = 0.025.
- In P, message-truth independence given history: agreement probability with the
  first signal a = pq + (1−p)(1−q); post-purchase correctness pa + (1−p)(1−a) =
  0.504 and 0.644 respectively. Both placebo purchases are harmful:
  Δ_P = −0.196, −0.306 — yet `C_P = +0.0275 > 0`: A assigns the placebo purchase
  to the history where it is less harmful. The A-over-Y advantage survives with
  NO leakage, while `W = E[A-I − A-P] = 0.198` remains positive.

Therefore "advantage survives placebo" is split into TWO separate questions:
(a) is `C_P > 0`? (b) does `W` fail to cross its margin? Neither alone is an
integrity violation. Negative or small W limits the content claim. `C_I − C_P`
is diagnostic, NOT a definitive leak detector or mechanism proof.

Correction to the v0.2 calibration note: `max(p,q)` in the binary example is NOT
an approximation — with two symmetric binary signals, balanced prior, known
above-chance accuracies, conditional independence and 0/1 reward, the optimal
decision on signal disagreement follows the more accurate signal exactly. This
identity does NOT automatically generalize to multiple witnesses or future
feedback.

## 5. Generative model (Q1/Q4 resolved to framework; parameters OPEN)

Small fresh finite core: binary truth; legal prefix; fixed public contract per
pair; fixed direct price in x; timely message; in some histories the possibility
of free feedback before the answer; ONE final decision. Embed two histories with
equal current posterior but different future-feedback possibility if a
beyond-threshold claim is intended. Purchase timing is not optional in v1.

The late control is separate and OUTSIDE the confirmatory core weights. To avoid
a vacuous test, the late control includes a FORCED purchase with identical cost
and path in I/P — if nobody buys, equality is uninformative. The old
DEV-ST-ID-v2 structure and pair_abs12 are meaningful only if corresponding
actions and feedback exist. Parameters, probability supports, weights, ε,
minimum mass and margins remain open decisions.

## 6. Computation of the legal reference (Q2)

Exact enumeration over the finite space; independent crosscheck by two routes:
(1) summation over complete worlds; (2) Bayesian recursion over histories.
Condition on the legal history FIRST and then optimize the action — never select
the best action per hidden truth. In P use fresh randomness independent of the
receiver's hidden world and future innovations, conditional on `(x,h)`. Real
messages and feedback may be correlated through truth; their joint distribution
is not necessarily preserved in P. Arrival status is fixed in the core.

## 7. Statistics (Q3)

- Minimum scientific benefit per claim is fixed in utility units, independent of
  agent output; the acceptance margin is distinguished from the surrogate value
  used for power design.
- Per receiver, `R_i = U_i(buy,I) − U_i(skip,I)` is the realized potential
  difference, NOT Δ. Under shared-path coupling `D = (g₁−g₂)(R₁−R₂)/2`; in
  exactly-same-decision pairs D is exactly zero. Variance is taken from the full
  distribution of D and its weighted within-block sum — not only from
  conditional Δ means.
- For the composite claim, power targets SIMULTANEOUS passage of C, W and B,
  via the joint block distribution or a conservative sum of type-II errors.
  No N is recommended before model and margins are fixed.
- If all fixed-policy expectations are exactly enumerable, the model outcome is
  known in advance; the sample estimate then primarily verifies implementation
  correspondence, not independent discovery of the same fact or generalization
  to a new environment. This limitation is recorded honestly in the protocol.

## 8. References and multiplicity (Q6)

- Best public-only decision `b*(x) = 1{μ(x) > 0}` with the shared continuation
  is pre-locked. This reference covers in expectation ALL h-independent
  selectors with the same action set and continuation.
- Composite single claim issued only if all of C, W, B pass: intersection-union
  test (IUT) at a pre-specified level per component; test independence not
  required. This does NOT license announcing multiple separate discoveries or
  simultaneous CI coverage.
- For multiple independent claims, the family and method (e.g. Holm for
  p-values or Bonferroni simultaneous intervals) are pre-specified.
- h-dependent references belong to the beyond-threshold claim family, not the
  x-only family.

## 9. Validity vs scientific verdicts — separated layers (REQUIRED correction)

### Layer 0 — experiment validity (INVALID gate)

Broken contract, unequal rate/cost, incorrectly swapped decision, forbidden
input, non-equal observable path in the late control, or key defects → INVALID,
with NO verdict about policy ability. Undelivered internal message differences
must not be confused with observable-path differences. Positive C_P alone does
NOT trigger this layer. An invalid experiment permits no verdict on success or
failure of agent capability.

### Layer 1 — allocation value: C = U(A,I) − U(Y,I)
Does the agent allocate its purchases better than the equal-resource control?

### Layer 2 — content substitution effect: W = U(A,I) − U(A,P)
Does substituting real content change performance? Interpreted with the recorded
limitation: part of the difference may stem from the harm of trusting placebo.
Clarify pre-freeze whether the target is merely the substitution effect or the
positive utility of the message vs ignoring it — the latter requires a
buy-and-ignore reference.

### Layer 3 — net benefit: B = U(A,I) − U(b*,I)
Does the adaptive policy create net benefit beyond the best public-only decision?

### Layer 4 — complexity interpretation
Does a simple threshold or structural rule create the same benefit? This layer
determines claim scope; it does not erase successes in earlier layers.

### Per-component statistical rule

For CI `[L,U]` and scientific margin δ:

| status | condition |
|---|---|
| PASS | L > δ |
| BELOW_REQUIRED_MARGIN | U < δ |
| INCONCLUSIVE | otherwise (boundary touch included) |

Failing the practical margin is not necessarily a negative effect. Separate
labels for negative effect, equivalence and negligible positive effect are
defined: equivalence requires the WHOLE interval inside an approved two-sided
margin; POSITIVE-NEGLIGIBLE only if the whole interval is positive and below
the negligibility bound; an interval crossing the bound is inconclusive.

### Composite verdict

    INVALID             if experiment integrity is violated
    PASS                if validity and all three scientific gates pass
    FAIL_COMPOSITE_CLAIM if at least one required condition is defensibly rejected
    INCONCLUSIVE        if none rejected but not all confirmed

If separate confirmatory claims are decided, their error control is also
pre-registered.

## 10. Falsification battery — corrected (F1–F8)

- F1/F4: clear failure against never-buy blocks the practical-benefit claim but
  does NOT erase positive C. A lower point estimate alone is not clear failure.
  "C superior with B inconclusive" is distinguished from "C superior with B
  rejected".
- F2: for a deterministic x-only selector, both members' proposals are identical
  and D = 0 path by path. For an h-independent randomized selector, only
  expectation-zero is guaranteed.
- F3/F8: equivalence requires the whole interval inside the approved two-sided
  margin; absence of superiority over a threshold is not necessarily
  equivalence. Equal utility does not prove equal decision maps. No outcome of
  this comparison alone identifies planning.
- F5: per section 4 — split into C_P and W questions; neither alone an
  integrity violation.
- F6: "inappropriate timing" replaced by "purchase at Δ < −ε and missed purchase
  at Δ > +ε". Mass and expected loss of both error types are measured against
  the legal reference; error is distinguished from random bad outcomes. The mere
  existence of some selection errors does not automatically reject the
  approximation. Attributing cause to another feature requires a specified
  intervention or control of that feature.
- F7: environment opportunity certificate pre-freeze, independent of agent
  wins/losses. Insufficient opportunity is not cured by increasing N or
  post-hoc removal of contexts.

## 11. Standard paragraph (mentor-approved transfer text)

> The confirmatory selector is a single pre-specified hand-crafted approximation
> `g_H`. The exact legal selector `g*` is an opportunity and calibration
> reference, not a fallback candidate. The continuation `f_I*` is shared across
> all arms, including forced decisions, and is not informed of channel
> assignment. Within each public context, the expected yoked contrast is
> `Cov(g_H, Δ_I | x)`, whereas the gain over the best public-only acquisition
> rule is `E[g_H Δ_I | x] − max(E[Δ_I | x], 0)`. Only the latter equals `G(x)`
> for the optimal selector. A positive placebo allocation contrast is not an
> integrity violation. Protocol validity, allocation benefit, content
> substitution, and net practical benefit receive separate verdicts before any
> composite claim.

## 12. Fundamental scientific limitation (recorded pre-freeze)

If the environment is fully finite, the generative model exactly known, and the
hand-crafted policy fixed and specified, not only G but even the expected
performance of g_H itself may be computable by complete enumeration. Then two
levels of evidence exist: analytic level (proof of what value the specified rule
creates in the specified model) and experimental-execution level (checking that
the real implementation, controls, world generation, information contract and
evaluator reproduce that theoretical behavior). This does not destroy VOI-1's
value: the first goal is creating an analyzable scientific problem for measuring
the quality of information allocation by bounded policies — not expecting
discovery of learning or general reasoning at this stage. VOI-2 matters for
testing acquisition of the rule from experience.

## 13. Inherited discipline (unchanged)

One official run; no seed changes; no post-hoc evidence replacement; hash
manifests and chunking of large files; arrival/use/action-change boundary
preserved; block-level independence; documentation consistency between the
preregistration and freeze manifest (the DEV-ST-ID-v2 documentation mismatch is
recorded as a historical limitation and must not recur).

## 14. Remaining open items before freeze-readiness review

O1. Exact numerical parameters of the generative model: probability supports,
    cost grid, context weights, free-feedback structure.
O2. ε, minimum mass m, scientific margins δ_C, δ_W, δ_B and equivalence margins.
O3. Power analysis and block count N (after O1–O2).
O4. Whether W targets substitution effect only or also buy-and-ignore utility.
O5. Final specification of g_H inputs for the chosen model (beyond the §2.1
    candidate form).
O6. Multiplicity method for any secondary claims.
O7. Exact late-control forced-purchase path specification.

## 15. Status

v0.3 answers the mentor's sixteen required corrections in structure; numerical
content (O1–O7) remains open. NOT freeze-ready. DEV-ST-ID-v2 remains at STOP,
its historical findings preserved. No implementation, simulation, pilot or
official execution is authorized or implied by this draft.
