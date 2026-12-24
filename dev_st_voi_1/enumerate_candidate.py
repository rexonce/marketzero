"""
DEV-ST-VOI-1 design-stage enumerator (DESIGN ANALYSIS ONLY — not experiment execution).
Computes exact Bayesian quantities for a candidate finite generative model:
Δ per history, diversity certificate mass, C/B/G for g_H and g*.

Model sketch (candidate parameters, OPEN):
- Truth T in {0,1}, prior 0.5
- Prefix: n0 independent initial signals accuracy p0, observe count k of '1's
  -> posterior over T; p_h = max posterior probability
- Legal channel-state indicator Z in {0,1} observed in prefix: free signal of
  accuracy qf arrives before the final answer with probability r_z (r_1 > r_0)
- Optional purchasable message: accuracy q, symmetric, cond. independent given T,
  timely, price c
- One final binary answer; reward 1 correct / 0 wrong; utility = reward - costs
"""
import itertools
import numpy as np

def posterior(prior, lik1, lik0):
    j1, j0 = prior*lik1, (1-prior)*lik0
    return j1/(j1+j0)

def acc_after_signals(post, signals):
    """probability correct under Bayes given current posterior `post` for T=1
    and future signals list of (accuracy, prob_arrive). Exact enumeration over arrivals/outcomes."""
    # enumerate all arrival/outcome combinations
    best = 0.0
    # each signal i: arrives with prob ri; if arrives outcome matches truth w.p. ai
    combos = []
    for (ai, ri) in signals:
        combos.append([(None, 1-ri), (1, ri*ai), (0, ri*(1-ai))])  # outcome relative to T=1 world; handle below properly
    # simpler: enumerate over truth explicitly
    def world_prob_and_correct(T):
        # returns expected posterior-correct probability mass contributed in world T
        total_corr = 0.0
        # enumerate arrivals/outcomes in world T
        n = len(signals)
        for bits in itertools.product(*[[(0,0),(1,0),(0,1),(1,1)] for _ in range(n)]):
            # bit = (arrived, outcome==1)
            pass
    return None

def exact_final_acc(post1, sig_specs):
    """
    Exact expected accuracy of final Bayesian answer.
    post1: current P(T=1).
    sig_specs: list of (accuracy a, arrival prob r) for future signals (indep given T, arrival indep).
    Enumerates over T, arrivals, outcomes; for each outcome pattern computes posterior
    and correctness of Bayes decision; weights by world probability.
    """
    n = len(sig_specs)
    total = 0.0
    for T in (0, 1):
        priorT = post1 if T==1 else 1-post1
        # enumerate arrival/outcome patterns
        # state per signal: 0=absent, 1=present outcome 1, 2=present outcome 0
        states = []
        for (a, r) in sig_specs:
            # in world T: prob outcome matches = a
            if T==1:
                states.append([(0, 1-r, 1.0), (1, r*a, a), (2, r*(1-a), 1-a)])
            else:
                states.append([(0, 1-r, 1.0), (1, r*(1-a), 1-a), (2, r*a, a)])
        # states entries: (state, prob, likelihood_ratio_factor_for_T1_vs_T0?) -- easier: compute joint probs per world directly
        for combo in itertools.product(*states):
            pT = priorT
            for (st, pr, _) in combo:
                pT *= pr
            # likelihood of this observation pattern under T=1 and T=0 for posterior
            # recompute: pattern fixed; need P(pattern|T) for both T
            # extract pattern
            pat = [c[0] for c in combo]
            def pat_prob(Tx):
                pp = 1.0
                for i, st in enumerate(pat):
                    a, r = sig_specs[i]
                    if st==0: pp *= (1-r)
                    elif st==1: pp *= r*(a if Tx==1 else 1-a)
                    else: pp *= r*((1-a) if Tx==1 else a)
                return pp
            l1, l0 = pat_prob(1), pat_prob(0)
            num = post1*l1
            den = num + (1-post1)*l0
            if den == 0: continue
            p_post = num/den
            total += pT*max(p_post, 1-p_post)
    return total

# candidate parameters (OPEN - design iteration)
p0 = 0.7      # initial signal accuracy
n0 = 2        # two initial signals
q  = 0.9      # purchasable message accuracy
qf = 0.85     # free signal accuracy
r1, r0 = 0.9, 0.0   # free signal arrival prob by channel state Z
c  = 0.15     # price

def prefix_posterior(k):
    # k = count of '1's among n0 signals accuracy p0, prior 0.5
    post = posterior(0.5, p0**k*(1-p0)**(n0-k), (1-p0)**k*p0**(n0-k))
    return post

def prefix_prob(k):
    from math import comb
    # marginal probability of count k
    return sum(0.5*comb(n0,k)*(p0**k*(1-p0)**(n0-k) if T==1 else (1-p0)**k*p0**(n0-k)) for T in (0,1))

print("=== Candidate model diversity certificate ===")
print(f"params: p0={p0} n0={n0} q={q} qf={qf} r1={r1} r0={r0} c={c}")
rows=[]
for z, rz in ((1,r1),(0,r0)):
    for k in range(n0+1):
        post = prefix_posterior(k)
        ph = max(post,1-post)
        # skip branch: final acc with possible free signal only
        acc_skip = exact_final_acc(post, [(qf, rz)])
        # buy branch: free signal (if any) + purchased message (always arrives, timely)
        acc_buy  = exact_final_acc(post, [(qf, rz), (q, 1.0)])
        delta = acc_buy - c - acc_skip
        rows.append((z,k,round(ph,4),round(acc_skip,4),round(acc_buy,4),round(delta,4)))
        print(f"Z={z} k={k} p_h={ph:.4f} acc_skip={acc_skip:.4f} acc_buy={acc_buy:.4f} Delta={delta:+.4f}")
