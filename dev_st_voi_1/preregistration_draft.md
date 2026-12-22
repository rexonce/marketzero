# DEV-ST-VOI-1 — Adaptive Value of Information
## Pre-registration DRAFT v0.2 (NOT FROZEN — incorporates mentor pre-freeze design review)

Status: DRAFT. Nothing here is binding until the frozen preregistration supersedes
it. No execution is authorized. v0.2 revises v0.1 according to the mentor's
pre-freeze design note (received 2026-12-23), whose key corrections are:
single-optional-acquisition framing, exact information contract, analytic
diversity certificate, 2x2 yoked-control factorial, conditional placebo, and a
pre-results falsification battery.

## 1. Falsifiable question

Does binding the acquisition decision to the legal history *of the same episode*
— at equal purchase count, equal direct cost, and identical message-use rule —
increase net utility relative to acquisition independent of that history?

**v1 tests only "should I buy?"** after a mandatory observation prefix. It does
NOT test when to buy, choice among multiple sources, or optimal stopping of
search. Timing is reserved for a separate multi-opportunity design if v1
succeeds.

## 2. Information and scoring contract

- `x` = the public contract: tariff, announced delay, horizon, available quality
  description. `h` = the legal observation prefix. Regime labels, hidden truth,
  block ids, arm membership, storage order, noise realizations, other episodes'
  information, and the computed value of purchase NEVER enter the agent's packet.
  If quality or delay is hidden, the legal reference must average over it too.
- Selection function `g(x,h) -> {buy, skip}`; continuation decision function `f`
  is SHARED across all arms. `f` sees only legal history, applied purchases, and
  messages actually arrived. `f` receives no intervention flags and no unapplied
  proposals. Out-of-ordinary-state handling rules are fixed in advance.
- Net purchase value at the decision point: Δ(x,h) = Q_legal(buy|x,h) −
  Q_legal(skip|x,h). Both branches include optimal continuation with legal
  information, including future free feedback. Direct cost is counted once.
  If buying displaces a rewarded action, the opportunity cost is already in the
  reward path and is not deducted again. Messages arriving after the final
  decision cannot affect it. Tie-breaking rules fixed ex ante.
- The legal reference conditions only on history and public model. The
  hidden-truth oracle is ceiling-only. If the legal reference is numerically
  approximate, its error bound is reported separately.

## 3. Pre-freeze diversity certificate (REQUIRED before freeze)

For each x, the prior-predictive distribution of histories and Δ must be pinned
analytically or by exact enumeration over the small state space. In main
contexts carrying pre-specified mass, BOTH events Δ > ε and Δ < −ε must have
meaningful probability. ε, minimum mass, context weights, and the share of
near-tie cases are fixed before confirmatory data. Always-buy/never-buy/late
contexts are controls but do NOT substitute for this within-context crossover.

For the single-opportunity version with optimal continuation, the adaptivity gap
of the best history-based choice over the best x-only choice is:

    G(x) = E[max(Δ,0) | x] − max(E[Δ | x], 0)

G(x) is aggregated with target weights and compared against the desired minimum
scientific effect. If the gap is small, enlarging the sample does NOT replace
redesign — the design is rejected pre-freeze. G is not the agent's performance;
if f is suboptimal, the achievable opportunity under that same f is assessed
separately.

"Fixed" means the acquisition decision is independent of h; rules with constant
parameters but h-dependent behavior ARE adaptive. A fixed policy will have the
best mean among fixed policies — the goal is not to eliminate that winner but to
prove exploitable adaptive opportunity exists.

### 3.1 Analytic example (calibration, NOT final design parameters)

Balanced binary truth; reward 1 correct / 0 wrong. Initial observation is a
signal of known accuracy p, p independent of truth, equiprobably 0.60 or 0.95.
Purchasable message accuracy 0.90, conditionally independent of the first signal
given truth, symmetric. Price 0.15; no other reward opportunity lost; timely
arrival. With Bayesian decision pre-message, expected accuracy given purchase is
max(p, 0.90): on disagreement the more accurate signal governs.

- weak history: Δ = +0.15 ; strong history: Δ = −0.15
- always-buy = 0.775 ; never-buy = 0.775 ; buy-only-on-weak = 0.850 ; hence
  G = 0.075. Random purchase at rate 1/2 = 0.775. (Equality of the two fixed
  references is not required in the real design.)
- This example is solvable by a simple threshold — suitable for control
  calibration, not proof of planning. For a harder contrast, at the same current
  uncertainty and price, one history indicates a free independent signal of
  accuracy 0.98 will arrive before the final decision and another indicates it
  will not. In the weak state, gross purchase value with the free signal present
  is at most 0.02; without it 0.30. The future-access indicator must be legal
  and observation-derived, not a cell name. A simple reference sensitive to that
  indicator is then also required.

Exact combinatorial enumeration (not the max() shorthand) is required for the
real design numbers.

## 4. The 2x2 intervention (core design)

Within one fixed public context, build two independent identically-distributed
worlds 1 and 2; prefixes are generated before purchase and shared across arms up
to the decision point. Proposals g are taken only from each member's own prefix.
Both buy and skip must be legal for both members.

**Factor 1 — allocation:** A: each member's own proposal is applied. Y: the
evaluator SWAPS proposals as (g2, g1) — the yoked control. History, truth,
feedback and any message remain the receiver's own. In each pair exactly the
same number of purchases and the same direct amount is paid. Realized
opportunity-cost differences may occur and are part of the selection consequence.
Pairs must NOT be constructed by weak/strong history, purchase decision, truth,
message or yield — enforcing "one weak one strong" makes the control
anti-adaptive. Same-decision pairs remain in the analysis. Matching is on the
public context only; the variable whose response-value is being measured must
not be held fixed. This contrast measures response to h beyond x.

**Factor 2 — content:** I: the receiver world's real message. P: placebo —
independent of receiver truth given (x,h), drawn from the predictive
distribution of the real message given (x,h) under the pre-run-known model. In
the binary example, agreement probability of placebo with the first signal is
p×0.90 + (1−p)×0.10, not necessarily 1/2. Rate, format, cost and delivery timing
identical. If arrival time itself is informative, it is fixed in the study core
or the whole delivery process is modeled.

Pre-message proposals and costs are identical across I/P. For each receiver the
potential message of one channel is shared between A/Y. Messages or decisions of
the other member are NEVER delivered to the agent; swapping is evaluator-only.
If g is stochastic, members' independent randomness is locked before the
intervention. The four arms A-I, Y-I, A-P, Y-P from one pair are NOT four
independent samples.

### 4.1 Quantities and interpretation

U = mean net utility of pair members. Differences are built within-pair first,
then aggregated within-block with fixed context weights.

1. **Primary:** U(A,I) − U(Y,I). Value of history-based allocation at equal
   purchase count and direct cost.
2. **Information-content witness:** U(A,I) − U(A,P). Effect of substituting the
   message for the same use mechanism; if the policy treats placebo as valid,
   part of the difference may be loss from trusting invalid messages — hence
   comparison with not-buying and, if needed, buy-and-ignore-message is also
   required.
3. **Practical benefit in this environment:** superiority of A-I over every
   strong pre-specified non-adaptive reference, including no-purchase with
   strong continuation. The best reference must NOT be selected on confirmatory
   data and then compared with a plain CI — use simultaneous paired differences
   with a pre-defined multiple-comparison method over a limited family, or a
   pre-locked analytic optimal reference.
4. **Diagnostic:** [U(A,I) − U(Y,I)] − [U(A,P) − U(Y,P)]. Difference in
   differences; A-P minus Y-P is not necessarily zero, since trusting
   uninformative messages may hurt more in some histories. Not by itself license
   for a capability claim.

Composite-claim acceptance conditions, test ordering, scientific-effect margin,
error-control method, inconclusive cases and control-failure rules must all be
defined before results. For "practical zero" an equivalence margin is required;
absence of significance is insufficient. In the late control, the I/P comparison
at equal purchase must be exactly equal at the path level; purchase-vs-skip
comparisons carry no such requirement.

## 5. References, analysis unit, claim boundaries

**References roster:** fixed action; never-buy with best free-information use;
always-buy; best x-only decision; cheap structural rule appropriate to the
environment; uncertainty threshold; simple cost/time/free-feedback rule; legal
reference; hidden-truth ceiling (never an execution competitor). If the old
environment structure is retained, pair_abs12 is also retained. The difference
over a simple threshold is a separate claim from the difference over
non-adaptive references.

**Independence unit:** the paired-worlds block. Block count is set by power
analysis and block-difference variance in the NEW design — NOT inherited from
DEV-ST-ID-v2 (its 8192/0.10/0.25 numbers do not transfer by tradition). Seeds,
versions, keys, weights, distance method, multiple-testing rules, invalidation
rules, stopping and reproducible outputs are locked before execution. No tuning
on confirmatory output.

**Minimum recording:** block key and member at the evaluator layer, legal
prefix, proposal and applied decision, cost and opportunity, arrival, subsequent
action, component and total scores, stream id and file fingerprint. The
arrival/use/action-change boundary is preserved. Large files are kept in
independent chunks with separate sizes and hashes.

**Claim boundary:** the present version is evaluated with a fixed policy and no
cross-episode state transfer. Within-episode belief updating is NOT learning the
purchase rule from experience. Learning claims require a separate study
(provisional DEV-ST-VOI-2): only the selector trains, f stays fixed, a
no-update control from the same initialization with matched experience and
resources, corrupted-feedback control, untouched post-lock test, and independent
training replications in inference. Generalization to a new family is a further
separate claim.

## 6. Pre-results falsification battery (answers locked before any results)

F1. If best never-buy beats the agent → outcome recorded as FAILURE of adaptive
    value; no adaptive-selection credit, regardless of placebo comparisons.
F2. If the agent succeeds by looking only at price and delay → the allowable
    claim is bounded to "cost/timing sensitivity", not history-based adaptive
    information selection; primary contrast must still pass for any stronger
    claim.
F3. If a simple uncertainty threshold matches the agent → the claim is demoted
    to "threshold-level adaptivity"; no planning/inference credit.
F4. If the agent beats the budget-matched control but not the best fixed policy
    → adaptive allocation shows within-resource benefit but no practical
    superiority; recorded as INCONCLUSIVE-PRACTICAL.
F5. If the advantage survives placebo substitution → alternative explanations
    investigated: leakage, structural exploitation, timing artifact; the run
    integrity status drops to FAIL pending resolution.
F6. If the agent buys at inappropriate times but wins via another environment
    feature → the win is attributed to that feature; detected by the
    diagnostic contrast (4) and per-regime breakdowns; no adaptive credit.
F7. If the analytic reference shows the achievable adaptivity gap ≈ 0 → the
    study is rejected BEFORE freeze (not after).
F8. If the agent is statistically better but practically negligible →
    classification is POSITIVE-NEGLIGIBLE (statistical significance without
    practical significance), not a capability pass.

## 7. Acceptance / failure / inconclusive rules (draft, numbers TBD at freeze)

- PASS (bounded adaptive information selection): primary contrast positive with
  CI95 entirely above the pre-registered practical margin; placebo witness
  consistent with information use; all integrity controls pass; superiority over
  every locked non-adaptive reference.
- FAIL: primary CI95 entirely below zero, or integrity failure, or F1/F5/F6
  triggered.
- INCONCLUSIVE: CI straddles the margin, mixed reference outcomes, or control
  results prevent attribution.
- Equivalence margin required for practical-zero claims.

## 8. Open questions remaining before freeze

Q1. Generative model exact specification: world families, context weights,
    grids for cost/delay/quality — must satisfy the diversity certificate.
Q2. Exact Bayesian Δ computation method and its verification (enumeration vs
    numeric approximation + error bound).
Q3. Power analysis: minimum scientific effect, block-difference variance
    estimate (from analytic derivation, not from DEV-ST-ID-v2 numbers), block
    count.
Q4. Whether to keep the DEV-ST-ID-v2 noise-oracle/free-feedback structure
    (enabling pair_abs12 retention) or simplify.
Q5. Exact f specification (shared continuation) and its optimality status.
Q6. Multiple-comparison control method across the reference family.
Q7. Whether g for the first study is the exact legal-optimal rule (making the
    adaptive arm identical to the legal reference by construction — measuring
    the environment's adaptive opportunity as much as the agent) or a
    hand-crafted approximation. Mentor input requested: measuring "adaptive
    selection capability of a fixed rule" vs "achievable adaptive value in the
    environment" differ in interpretation.

## 9. Status

Ready for protocol drafting only after Q1–Q7 are resolved and the mentor
approves. NOT freeze-ready. DEV-ST-ID-v2 is at STOP; no further official
execution of it occurs. This draft inherits its measurement discipline, not its
numbers.
