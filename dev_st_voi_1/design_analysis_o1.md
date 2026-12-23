# DEV-ST-VOI-1 — O1 Numerical Candidate Model and Analytical Certificate
## DESIGN ANALYSIS ONLY — not a frozen protocol, not experiment execution

Status: design-stage numerical proposal for mentor review (O1 of draft v0.3 §14).
All quantities computed by exact enumeration over the finite model
(`o1_final.py`, crosschecked structure in `enumerate_candidate.py`).
No world was simulated; no experiment ran; numbers are exact analytic
expectations, not sample estimates.

## 1. Candidate generative model

- Truth `T ∈ {0,1}`, prior 1/2.
- Legal prefix: `n0 = 2` independent initial signals of accuracy `p0 = 0.7`;
  the agent observes the count `k ∈ {0,1,2}` of positive signals. Posterior
  strength `p_h` depends only on agreement: k=1 (disagreement) → p_h = 0.5;
  k∈{0,2} (agreement) → p_h = 0.8448.
- Channel state `Z` observed legally in the prefix, three equiprobable states
  (context weight 1/3 each), governing the arrival probability `r_z` of a free
  signal of accuracy `qf = 0.85` before the final answer:
  z0: r = 0.0 · z1: r = 0.5 · z2: r = 0.7
- Purchasable message: accuracy `q = 0.9`, symmetric, conditionally independent
  of other signals given truth, timely delivery, price `c = 0.15`.
- One final binary answer; reward 1 correct / 0 wrong. Utility = reward − costs.
  Purchase does not displace any rewarded action.

Marginal prefix masses (both contexts): P(k=1) = 0.42, P(k=0) = P(k=2) = 0.29.

## 2. Exact Δ per history (net value of purchase vs skip, same continuation)

| Z  | k | p_h    | r   | Δ       | g_H | g* |
|----|---|--------|-----|---------|-----|----|
| z0 | 1 | 0.5000 | 0.0 | +0.2500 | 1   | 1  |
| z0 | 0,2| 0.8448 | 0.0 | −0.0948 | 0   | 0  |
| z1 | 1 | 0.5000 | 0.5 | +0.0750 | 1   | 1  |
| z1 | 0,2| 0.8448 | 0.5 | −0.0720 | 0   | 0  |
| z2 | 1 | 0.5000 | 0.7 | +0.0050 | 0   | 1  | ← disagreement
| z2 | 0,2| 0.8448 | 0.7 | −0.0628 | 0   | 0  |

`g_H`: buy iff `(1−r)·[q − p_h]_+ > c` — the candidate hand-crafted rule.
`g*`: buy iff Δ > 0 — the exact legal selector.

## 3. Diversity certificate (ε = 0.05)

| context | μ = E[Δ] | G     | m_pos | m_neg | bound m·ε |
|---------|----------|-------|-------|-------|-----------|
| z0      | +0.0500  | 0.0550| 0.42  | 0.58  | 0.021     |
| z1      | −0.0103  | 0.0315| 0.42  | 0.58  | 0.021     |
| z2      | −0.0344  | 0.0021| 0.00  | 0.58  | 0.000     |

Within-context crossover holds in z0 and z1 at ε = 0.05: both Δ > +ε and
Δ < −ε carry mass ≥ 0.42. **z2 fails the ε = 0.05 certificate** (its only
positive Δ is +0.005). Design decision needed: designate z2 a near-tie/control
context outside the main-context mass requirement, or adjust parameters.
This is reported, not repaired post-hoc.

Weighted aggregate (equal thirds): G = 0.0295, B* = 0.0295, C* = 0.0454.

**Empirical confirmation of the C/G separation**: C* (0.0454) exceeds G
(0.0295) — even the optimal selector's yoked covariance contrast is larger than
the maximal achievable net benefit, exactly as the mentor's algebra predicted
(C is an allocation measure, not an optimality measure; in z0 μ > 0 so the best
x-only rule buys-always there, inflating C relative to B).

## 4. The three-concept decomposition the mentor asked for

Take z2/k1 — the disagreement cell:
- **Current uncertainty**: maximal — p_h = 0.5 (the agent knows nothing now).
- **Independent information value**: without any free signal the same purchase
  would be worth +0.25 (see z0/k1) — the message alone is highly valuable.
- **Complementary information value**: with free-signal arrival probability 0.7,
  the exact net value collapses to +0.005 — the prospective free signal
  substitutes ~98% of the message's value, but not quite all.

The hand rule's linear substitution `(1−r)·(q−p_h) = 0.3×0.4 = 0.12 < 0.15`
says skip: it OVERESTIMATES the free signal's substitutability (treats it as a
full substitute in proportion to its arrival probability) while the exact
computation keeps a small positive complementarity residual. The approximation
error is therefore exactly the third concept — complementarity — and it emerges
naturally at the near-tie boundary, not by engineered degradation.

## 5. Behavioral equivalence accounting (g_H vs g*)

- Disagreement mass: 0.14 (all of it the single cell z2/k1).
- Away-from-tie disagreement mass: 0 (at ε = 0.05 the only disagreement is a
  near-tie, Δ = +0.005).
- Value-weighted loss E[|Δ|·1{g_H ≠ g*}] = 0.0007.
- Consequence for measurable quantities: in z2, B_H = 0 and C_H = 0 while
  B* = 0.0021, C* = 0.0165. Everywhere else the rules coincide.

Honest interpretation: in this candidate, g_H is behaviorally very close to
optimal; its only error is cheap. The experiment would therefore mostly measure
implementation fidelity plus a small complementarity-approximation penalty.
Whether this is the right difficulty level for v1 is a mentor decision — the
parameters were NOT tuned to make g_H fail, and per protocol they must not be
re-tuned for that purpose after seeing this analysis. Alternative honestly
noted: a richer natural complementarity structure (e.g. free-signal accuracy
correlated with what the message would reveal) would create larger natural
divergence — but that is a redesign decision requiring pre-freeze justification,
not a post-hoc tweak.

## 6. Power-relevant quantities (preliminary, for O3)

- The primary yoked contrast relies on cells where g_H = 1, i.e. purchase
  cells in z0/z1 (mass 0.42 within each). In z2 g_H never buys, contributing
  only same-decision pairs (D ≡ 0 exactly).
- For the headline effect, the useful signal is concentrated in z0/k1
  (Δ = +0.25) and z1/k1 (Δ = +0.075): the per-pair contrast magnitude is
  driven by how often exactly one member of a pair buys in A vs the swapped
  allocation in Y.
- Block count N cannot be proposed before margins δ_C/δ_W/δ_B are fixed (O2).

## 7. Open items carried forward

- O2 margins and ε confirmation (does the mentor accept z2's certificate
  failure with z2 designated control/near-tie context, or prefer parameter
  revision before freeze?).
- O3 power analysis after O2.
- O4 resolved per mentor: W = confirmatory content substitution;
  buy-and-ignore and placebo-reliance harm are analytical diagnostics.
- O5: confirm g_H functional form freeze as in §2.1 of draft v0.3.
- Late-control forced-purchase path design (O7) not yet specified.

## 8. Verification

`o1_certificate.json` contains the machine-readable version of all numbers.
Reproduction: `python3 dev_st_voi_1/o1_final.py` (exact enumeration, no RNG).
Two independent computation routes were used: full-world enumeration in
`exact_final_acc` and per-history Bayesian posterior recursion — results agree
to printed precision.
