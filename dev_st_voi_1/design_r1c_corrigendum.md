# DEV-ST-VOI-1 R1-C — Information Sets, Accessibility and Attribution Corrigendum
## Short theoretical corrigendum — DOCUMENTATION ONLY, no new model, no execution

Corrects and completes the R1 feasibility memo (d4f4556) per the mentor's
review. Also cross-references design_o2_appendix.md as required by the
non-blocking erratum note. Historical documents are not rewritten.

## R1-C1. Equality condition — corrected

With d = E[Δ|S]:

    E[[d]₊] − E[g·Δ] = E[ (1−g)·[d]₊ + g·[−d]₊ ] ≥ 0

Equality requires buying when d > 0 and not buying when d < 0; at d = 0 both
actions are equivalent. The contractual reference does not buy at ties, but
this convention must not be confused with mathematical uniqueness of the
maximizer: any tie-breaking at d = 0 achieves the same value. Registered.

## R1-C2. Correction of R1 §5 — the three k=1 cells belong to DIFFERENT S classes

The mentor's correction is exact and accepted. In O1, x = z and S = (z, p_h).
The three k=1 cells with posterior 1/2 sit in three DIFFERENT S classes (z0,
z1, z2), not one. Since r = r(z) is a function of the public contract:

    Var(r | S) = 0

— the legal variation of r across the channel states is NOT beyond-S variation
at all. Even if the sign of Δ had flipped across contexts, G_extra would still
be zero as long as Δ remains a function of (z, p_h). My §5 claim that "the
variation required for beyond-S value existed legally" is therefore REJECTED:
what existed was variation across different S classes, which is definitionally
inside-S information.

Two propositions now separated:
1. In the current family with fixed public contract and symmetry, Δ is a
   function of S — hence G_extra = 0 for ANY parameter choice in this family.
2. In the specific O1 candidate, additionally the SIGN of Δ is only a function
   of confidence (k=1 vs agreement) — a stronger, model-specific fact.

The decomposition, with V(I) = E[[E[Δ|I]]₊] for information set I and H the
full legal pre-purchase history:

    V(H) − V(p_h) = [V(H) − V(S)] + [V(S) − V(p_h)]

In O1, V(H) − V(S) = 0 because Δ is S-measurable. Separately, V(S) − V(p_h) = 0
in this specific candidate because d_S = Δ is positive for k=1 in every
context and negative for agreement in every context. At fixed confidence, z
changes the magnitude but not the sign of d_S. Thus a confidence-only rule
attains V(S). For the hand rule, exact check consistent with previous numbers:

    E[g_H·Δ] − V(S) = B_H − G = −7/10000

## R1-C3. Quantitative accessibility — proved

Define T = the selector's actually usable legal information set (not the whole
history, not the rule's output). Assume nested information S ⊆ T ⊆ H.

**Non-negativity V(T) ≥ V(S):** since [·]₊ is convex, Jensen for conditional
expectations gives, writing d_T = E[Δ|T],

    [E[Δ|S]]₊ = [E[d_T | S]]₊ ≤ E[ [d_T]₊ | S ]

and taking expectations V(S) ≤ V(T). ∎  Hence G_access = V(T) − V(S) ≥ 0.

**Upper bound:** since T ⊆ H and the same argument gives V(T) ≤ V(H) = E[[Δ]₊]
(because Δ is H-measurable, d_H = Δ), we get

    0 ≤ G_access ≤ G_extra = V(H) − V(S)   ∎

**Exact form:** applying the fundamental identity of R1 §2 within each S class
to the pair (S, T) instead of (S, H):

    G_access = E[ min( E[[d_T]₊ | S], E[[−d_T]₊ | S] ) ]

with the same one-line proof: per class, a − max(a−b, 0) = min(a,b) where
a = E[[d_T]₊|S], b = E[[−d_T]₊|S]. ∎

**Necessary and sufficient positivity (finite model):** G_access > 0 iff some
S class of positive mass exists within which d_T takes BOTH signs with positive
conditional probability. Mere observability of a varying feature is NOT
sufficient — the feature must actually move the conditional expected purchase
value across zero. Registered: sign change of Δ (environment opportunity) and
sign change of d_T (selector accessibility) are different conditions.

**Rule-quality decomposition:** define R_rule(g) = V(T) − E[g·Δ], the value the
selector's information could have delivered minus what the rule actually
harvests. Then the exact telescoping identities:

    E[g·Δ] − V(S) = G_access − R_rule(g)
    V(H) − E[g·Δ] = [V(H) − V(T)] + R_rule(g)

Interpretation: the harvest over the S-baseline equals accessible opportunity
minus rule loss; the total unrealized value splits into information the
selector never had (V(H) − V(T)) plus rule loss given what it did have.

**Classification corrected:**

    Barren:       G_extra = 0
    Inaccessible: G_extra > 0 and G_access = 0
    Operative:    G_access > 0   — does NOT imply rule success;
                                   access may be partial

If T does not contain S, V(T) − V(S) compares T alone with S alone and can be
negative. Let U = S ∨ T denote joint observation. The value of adding T to S
is V(U) − V(S) ≥ 0, not generally V(T) − V(S). The latter equals
[V(U) − V(S)] − [V(U) − V(T)]. The preceding G_access classification assumes
S ⊆ T ⊆ H. U is a comparison only; the selector still receives T alone.

## R1-C4. Attribution and checklist correction — the five conditions are NOT iff

The claim of necessity-and-sufficiency for the §8 checklist is withdrawn. Four
layers are now separated:

1. **Existence** of mathematical environment opportunity (G_extra > 0);
2. **Attribution** of the opportunity to future information structure;
3. **Accessibility** of the information to the selector (G_access > 0);
4. **Practical significance** and design coverage.

**Posterior decomposition.** With Π = (x, π_h), π_h the FULL posterior over
current truth, the exact telescoping:

    G_extra = [V(Π) − V(S)] + [V(H) − V(Π)]

For claims about future information structure, the SECOND component is the
subject of investigation — but its positivity alone does NOT prove causal
attribution to future structure: any additional variation in H beyond Π could
in principle carry it. Required controls: price, the conditional law of the
purchasable message, reward, action space, time constraints, and the shared
continuation must all be fixed within the comparison. Registered warning:
fixing the marginal accuracy of the message does NOT fix its joint law with
future information.

**Conditional impossibility result — verified:** if within every Π class,
under either action, the joint law of all future observations and all
reward-relevant variables is the same, then with the shared Bayesian
continuation the continuation values of both branches are constant within the
class, hence Δ is constant within the class, hence min(a,b) = 0 there and

    V(H) − V(Π) = 0

This is impossibility UNDER SPECIFIED ASSUMPTIONS (joint-law invariance within
posterior classes) — not an impossibility theorem for all finite models. The
question for general finite models remains open and unexamined.

**Checklist corrections:**
- The fifth condition is NOT necessary for positive G_extra: if within a class
  both signs of Δ carry positive mass but all values satisfy 0 < |Δ| < ε, the
  mathematical opportunity is still positive — ε is a significance contract,
  not a mathematical boundary.
- The Δ ≤ 1/32 finding in O1 concerned the DIVERGENCE OF THE TWO SELECTORS —
  not sign change of Δ within a single S class. These are separate events and
  are now registered separately.
- ε and m remain the historical O2 contract; neither transfers automatically
  to R1 or any successor.

## Status

R1-C complete for mentor review. No new candidate, no finite numerical model,
no parameter or weight changes, no new selector inputs, no margins, no search,
no code, no N, no power analysis, no freeze, no implementation, no simulation,
no pilot, no execution. The historical v0.3 objective is preserved; the
behavioral divergence of g_H and g* remains a non-criterion for environment
selection. O2 CLOSED. O3 BLOCKED. DEV-ST-ID-v2 STOP. FMRB4 INCONCLUSIVE.
