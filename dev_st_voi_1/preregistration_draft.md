# DEV-ST-VOI-1 — Adaptive Value of Information
## Pre-registration DRAFT v0.1 (NOT FROZEN — subject to mentor review before freeze)

Status: DRAFT. Nothing in this document is binding until the frozen preregistration
supersedes it. No execution is authorized by this draft. This draft follows the
scientific succession: DEV-ST-ID-v2 established a calibrated measurement instrument
(CALIBRATION-PASS, independent review ACCEPTED within bounded scope); DEV-ST-VOI-1
uses that instrument class to ask the next scientific question.

## 1. Scientific question

Can a policy decide *adaptively* — using only legally observable history — whether
acquiring additional information is worth its cost, under a distribution of
information costs, delays and qualities?

Null/comparator framing: an adaptive policy must beat BOTH
(a) every fixed (non-adaptive) reference policy at equal or greater information
    budget, AND
(b) budget-matched non-adaptive ablations of itself,
by a pre-registered practical margin, or no adaptive-information-selection
capability credit is awarded.

This experiment separates two concepts that DEV-ST-ID-v2 deliberately did not
separate:
- **Ability to select valuable information** (a hand-crafted adaptive rule may
  pass) from
- **Learning to select information** (requires the policy to infer the value
  structure from experience, not from designer priors).

DEV-ST-VOI-1 tests the first. Learning is explicitly out of scope and reserved for
a successor experiment (provisional name DEV-ST-LRN).

## 2. Why this is the right next question

In DEV-ST-ID-v2, `audit1_then_commit` knew in advance that auditing once was good.
A genuinely more intelligent agent must decide:
- Do I need more information at all?
- Is what I already observe sufficient?
- Is information worth its cost here?
- Will it arrive before the decision opportunity ends?
- Can cheaper inference substitute for acquisition?
- When should exploration stop and exploitation begin?

The theoretical object is the net value of information:

VOI_net(h_t) = E[U | acquire info at h_t] - E[U | act now at h_t]

including direct cost, opportunity cost, and effective-horizon reduction. In
multi-stage designs the comparison is against continuation value, not the best
myopic action.

## 3. Environment sketch (to be pinned in the frozen protocol)

Single latent state per episode with a hidden binary structure (as in DEV-ST-ID-v2
families), extended so that ALL of the following regimes occur with non-trivial
probability across blocks:

1. **audit-optimal**: information is cheap, fast, accurate — auditing is the best
   action.
2. **audit-harmful**: information cost exceeds its maximum possible benefit —
   acting on prior knowledge is best; any audit loses utility.
3. **inference-sufficient**: the legally observable feedback stream already
   identifies the optimal action within the horizon — auditing is redundant.
4. **too-late**: information is valuable in principle but arrives after the
   decision deadline — acquiring it is pure loss (inherited MD-02 semantics:
   decisions at t in {0..11}; late arrival is valid in the generator but not a
   decision time).
5. **act-now-optimal**: delay itself is costly enough that even free information
   is dominated by immediate commitment.
6. **continuation-switching**: one additional cheap observation changes whether
   further exploration is worth it — the correct policy is non-stationary in the
   information state.

Hard design requirement (verified analytically BEFORE freeze, not after results):
no fixed policy (always-audit, never-audit, fixed-S1, audit1-then-commit) may be
the natural winner of the whole experiment. The regime mixture must be balanced
so that each fixed policy is dominated in at least one regime, while remaining
competitive in others. The mixture weights are frozen pre-registration parameters.

## 4. Information acquisition mechanics (draft)

- Auditing at time t costs c_a drawn per-episode from a frozen distribution
  (discrete grid, e.g. {0.05, 0.2, 0.55, 1.0} in the same utility units as
  DEV-ST-ID-v2, exact values TBD in freeze).
- Arrival delay d drawn per-episode from a frozen distribution including
  mass at beyond-horizon (late) values.
- Information quality q (accuracy of the revealed signal) drawn per-episode from
  a frozen distribution, including mass at q near chance (worthless) and q = 1
  (perfect).
- At each decision time t in {0..11} the policy chooses among:
  {commit to S1..Sk, acquire information, wait/observe free feedback}.
- Horizon ends at t = 12; unresolved episodes score a frozen default.

All randomness flows through the same RNG discipline as DEV-ST-ID-v2 (block-seeded,
manifest-logged, provenance-recorded).

## 5. Reference policies (mandatory roster)

1. fixed_S1 — never audits, always commits to the same action.
2. never_audit_best_prior — never audits, commits to the prior-optimal action
   (analytic).
3. always_audit — audits at t=0 whenever possible, then acts optimally on result.
4. audit1_then_commit — the DEV-ST-ID-v2 incumbent (fixed script).
5. budget_matched_random_audit — audits at uniformly random times with a
   per-episode budget matched to the adaptive policy's realized mean budget
   (matching rule frozen before any results are observed).
6. uncertainty_heuristic — a simple threshold rule on a legal uncertainty
   statistic (exact statistic frozen in protocol).
7. structure_aware_pair — the DEV-ST-ID-v2 structural-shortcut reference, adapted.
8. dp_oracle_legal — dynamic-programming optimal policy using ONLY legally
   observable information (belief-state MDP solution). This is the strongest
   legal reference and defines the adaptive ceiling.
9. hidden_oracle — has access to hidden truth: THEORETICAL CEILING ONLY, never
   an execution competitor.
10. adaptive_under_test — the policy whose capability is in question
    (first instance: a hand-crafted belief-updating VOI rule — explicitly NOT a
    learned policy; learning claims are out of scope).

## 6. Critical causal ablations (built in from the start)

### 6.1 Information ablation
Replace real information with placebo messages of identical cost, timing and
observational structure (inherited DEV-ST-ID-v2 placebo machinery with provenance
logging). Prediction: adaptive policy performance collapses to the never-audit
level; any residual advantage is evidence of leakage or structural exploitation,
not information use.

### 6.2 Adaptivity ablation
Disable the adaptive acquisition-timing mechanism while keeping a budget-matched
information allowance: the ablated policy receives the same mean number of audits
at designer-fixed times. If the adaptive advantage disappears under this ablation
while resources are comparable, we have much stronger evidence that *timing
selection itself* carries the value. The budget-matching rule is fixed before
results are observed.

### 6.3 Inherited integrity controls
Scramble tests, causality controls and horizon-boundary (late) exact-zero paired
checks inherited unchanged in spirit from DEV-ST-ID-v2; any weakening requires
mentor-reviewed amendment.

## 7. Measurement and statistics (inherited discipline)

- Independent replicate blocks (target: same order as DEV-ST-ID-v2, final count
  fixed at freeze after power analysis on pilot-free analytic variance bounds).
- Primary contrast: paired utility difference adaptive vs strongest legal
  reference (dp_oracle_legal and each fixed reference), CI95 with
  block-level independence unit; no inflation by steps/policies/cells.
- Practical significance threshold pre-registered (delta_prac TBD; in DEV-ST-ID-v2
  it was 0.25 — keep or justify change at freeze).
- Classification of outcomes reuses the DEV-ST-ID-v2 machinery (direction,
  magnitude, evidence-of-negligible exact-zero machinery where applicable).
- One official run, once, no seed changes, no post-hoc evidence replacement.

## 8. Explicit non-goals

- No learning-capability claims (hand-crafted adaptive rule only in v1).
- No profitability/trading claims; synthetic environment.
- No claim that success here implies market intelligence — this is stage 2 of a
  7-stage chain; promotion requires independent evidence per stage.

## 9. Open design questions for mentor review (before freeze)

Q1. Regime mixture weights and cost/delay/quality grids: exact values must make
    the no-fixed-winner property analytically verifiable. Proposal: derive the
    balance condition symbolically and pin values satisfying it.
Q2. Is dp_oracle_legal tractable in the belief-state MDP at horizon 12 with the
    chosen grids? If not, define the strongest tractable legal reference instead.
Q3. Budget-matching rule for adaptivity ablation: match mean audit count per
    episode ex post (using the adaptive policy's own realized mean, frozen as a
    deterministic function of seed-independent design), or fix ex ante?
Q4. Should the free feedback stream carry information about regime identity
    (making inference-sufficient regimes possible) at exactly the DEV-ST-ID-v2
    noise structure, or a simplified one?
Q5. Power analysis: minimum effect of interest and block count.

## 10. Provenance and reporting commitments

- All artifacts hash-manifested at run time; closeout package format inherited
  from DEV-ST-ID-v2 (small files raw, large files gzipped, independent hash
  re-verification report).
- The historical documentation inconsistency noted in DEV-ST-ID-v2 review
  (FREEZE_CANDIDATE_NOT_FROZEN vs FROZEN) is recorded as a documentation
  limitation of the predecessor experiment; this experiment's freeze manifest
  must be internally consistent from the start.
