# DEV-ST-VOI-1 R1 — Decision-Relevant Information Beyond Public Context and Current Confidence
## Theoretical feasibility memo — DOCUMENTATION ONLY, no numerical candidate, no execution

Status: theoretical memo requested by the mentor before any new numerical
candidate. The historical v0.3 objective is preserved: can a hand-crafted rule
allocate information purchases better than the equal-cost yoked control? This
memo changes no objective automatically and freezes nothing.

## 1. Definitions

- `x` — all legal public information (contract: tariff, announced delay,
  horizon, quality descriptions).
- `p_h` — current posterior probability of the more likely answer.
- `S = (x, p_h)` — the compressed state. The comparison reference is the BEST
  legal function of S with the same actions and continuation, not a specific
  threshold rule:

    d(S) = E[Δ | S],   b*_S = 1{ d(S) > 0 }

- `G_extra = E[[Δ]₊] − E[[E[Δ|S]]₊]` — the extra decision value available to a
  selector with information beyond S, relative to the best S-only selector.

## 2. The fundamental identity — proved symbolically

**Claim:** `G_extra = E[ min( E[[Δ]₊ | S], E[[−Δ]₊ | S] ) ]`

**Proof.** Work within a fixed value s of S; outer expectation over S restores
the claim. Write a = E[[Δ]₊|s], b = E[[−Δ]₊|s]. Since Δ = [Δ]₊ − [−Δ]₊,
E[Δ|s] = a − b. Also E[[Δ]₊|s] = a. Then the per-s integrand of G_extra is

    a − max(a − b, 0) = { b  if a ≥ b;  a  if a < b } = min(a, b).  ∎

**Necessary and sufficient positivity condition (finite model):** G_extra > 0
iff there exists a value s of S with P(S = s) > 0 such that BOTH
P(Δ > 0 | s) > 0 AND P(Δ < 0 | s) > 0 — within a single compressed-state class,
the purchase value must take both signs with positive conditional probability.
If within every S-class Δ is (almost surely) of one sign or constant, then
min(a,b) = 0 everywhere and G_extra = 0 exactly.

## 3. The two independent barriers

**Barrier 1 — environment opportunity.** Does the environment contain
decision-relevant information beyond S at all? If Δ is (a function of S in
essence) constant within each S-class, there is nothing extra to harvest:
G_extra = 0 regardless of the selector.

**Barrier 2 — selector information accessibility.** Even when G_extra > 0, a
selector whose inputs are limited to S cannot harvest it. Proof: if g is a
function of S only, then

    E[g·Δ] = E[ g(S)·E[Δ|S] ] ≤ E[ max(E[Δ|S], 0) ] = E[[E[Δ|S]]₊]

with equality iff g buys exactly on {d(S) > 0}. The best S-only selector
harvests exactly E[[E[Δ|S]]₊] — strictly less than E[[Δ]₊] whenever G_extra > 0.
The two barriers are independent: an environment may offer beyond-S value that
a given selector cannot use; a selector may have access to extra variables that
carry no decision value; and only when BOTH barriers are absent does rule
quality become the operative question.

## 4. Application to the O1 candidate — both barriers confirmed present

In the O1 candidate: x = z (channel state), and since the model is symmetric,
the posterior depends only on the agreement class k, so p_h is determined by k.
Hence S determines (z, k-class), and Δ is exactly a function of (z, k-class) —
a function of S. Within every S-class Δ is constant. Therefore:

    min(a, b) = 0 in every class  ⟹  G_extra = 0 exactly.

Barrier 1 is total: the environment offers zero beyond-S decision value. This
is the rigorous form of the earlier registration "BEYOND_CONFIDENCE_OPPORTUNITY:
ZERO_IN_CURRENT_MODEL".

Additionally the hand rule g_H in the candidate is a function of (p_h, r) with
r determined by x — hence a function of S — so even hypothetically it could not
have harvested beyond-S value (Barrier 2 would also have bound it). In the
candidate this second barrier is vacuous since the first is total; it is
registered for future designs.

## 5. Why the legal variation in O1 was insufficient despite existing

Important negative clarification: O1 DID contain legally observable variation in
future information structure within fixed posterior — in the k=1 cells the
posterior is exactly 1/2 across z0, z1, z2, while the free-signal arrival
probability r varies legally and observably across the three channel states
(0, 1/2, 7/10). So the variation REQUIRED for beyond-S value existed legally.
Yet G_extra = 0 because the substitution was never strong enough to flip the
sign: Δ remained positive (+1/4, +3/40, +1/200) in all three. The magnitude
responded to r — the decision-relevant sign did not. Registered: legal
observability of future-structure variation is necessary but NOT sufficient;
the variation must be strong enough to reverse the purchase decision somewhere
within an S-class.

## 6. Confidence-fixed vs posterior-fixed

In binary models the posterior over truth is one-dimensional: it is fully
described by confidence p_h PLUS the direction of the more likely answer. Two
histories can share p_h while disagreeing about WHICH answer is likely — using
confidence alone as the state contaminates direction as a confounder. For
attributing extra value to future feedback structure, comparisons must hold the
FULL posterior fixed (direction included), not merely confidence. In
higher-dimensional models full-posterior matching is strictly stronger than
confidence matching. Registered as a design requirement for any future
candidate: within the comparison classes, the full posterior over current
truth is fixed, and only the legally observable future-information structure
varies.

## 7. Which legal history differences may drive the conditional law of future information

For a future candidate to possess beyond-S opportunity WITHOUT confounding:
- the public contract x is fixed within the class: identical price, identical
  message quality, identical announced delay — so price/quality differences can
  never be the substitute explanation of a decision difference;
- the full posterior over current truth is fixed within the class;
- some legally observable prefix feature varies the conditional law of future
  information (e.g., the arrival probability or precision of future free
  feedback) — and this feature must genuinely be observable in the legal prefix,
  not a renamed public variable smuggled into the history and not a regime
  label or any forbidden information;
- the variation must be strong enough that Δ changes sign across it within the
  class (per §5).

No public variable may be renamed "private" by convention; the behavioral
divergence of g_H and g* must not be a selection criterion for the environment;
and no environment may be chosen because the agent wins or loses in it.

## 8. Necessary and sufficient feasibility checklist for any future candidate

A future candidate possesses genuine beyond-S adaptive opportunity iff all hold
simultaneously:
1. ∃ an S-class with positive mass in which the legally observable future-
   information structure varies;
2. within that class, Δ takes both signs with positive conditional probability
   (equivalently min(a,b) > 0);
3. the varying feature is legal prefix information available to the selector —
   so Barrier 2 does not bind for the selector actually tested;
4. price, message quality and full current posterior are fixed within the
   class (no confounding channel);
5. the sign flip is not confined below the ε tension band in a way that makes
   the diversity requirement structurally impossible — the O1 impossibility
   finding (divergence confined to Δ ≤ 1/32 < ε) is the cautionary precedent.

Whether a finite model satisfying all five can be constructed simply is NOT
answered here; no numerical candidate is proposed. If under existing
assumptions such a construction is impossible, that impossibility result is
itself a valid scientific outcome and would be registered as such — no
engineering of a positive result is required or desired.

## 9. Separation from selector quality

Even with all five conditions satisfied, the experiment then measures whether
the hand-crafted rule exploits the opportunity — a third independent question.
The three outcomes must be reported separately: environment opportunity absent
(Barren), opportunity present but inaccessible to the selector (Inaccessible),
opportunity present and accessible (Operative) — only the third is a suitable
ground for examining decision-rule quality, and even then subject to all other
design components.

## 10. Status

Theoretical memo complete for mentor review. No numerical candidate, no code,
no N, no power analysis, no freeze, no implementation, no simulation, no pilot,
no official execution. No O2 scientific margin transfers automatically to any
new claim. O3 BLOCKED. DEV-ST-ID-v2 STOP. FMRB4 INCONCLUSIVE.
