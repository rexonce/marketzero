"""
O1 exact-fraction recomputation — independent algebraic route.
DESIGN ANALYSIS ONLY. Uses fractions.Fraction throughout; NO float rounding
before any decision. This is a genuinely independent implementation:
it derives posteriors and continuations by direct algebraic enumeration over
complete world states (T, signal outcomes, arrivals) rather than reusing
exact_final_acc from enumerate_candidate.py.
"""
from fractions import Fraction as F
from itertools import product

# exact parameters as fractions
p0 = F(7,10); q = F(9,10); qf = F(17,20); c = F(3,20); n0 = 2

def post_T1_given_count(k):
    # prior 1/2; P(k|T=1) prop p0^k (1-p0)^(n0-k); T=0 mirrored
    l1 = p0**k * (1-p0)**(n0-k)
    l0 = (1-p0)**k * p0**(n0-k)
    return l1/(l1+l0)

def enum_final_acc_exact(post1, sig_specs):
    """Independent route: enumerate complete worlds (T, arrivals, outcomes)
    tracking joint probability mass; group outcomes by observation pattern;
    decision per pattern by exact posterior. Returns exact Fraction accuracy."""
    # sig_specs: list of (accuracy a, arrival r) as Fractions
    # pattern space: each signal -> absent / + / -
    n = len(sig_specs)
    acc = F(0)
    # iterate over truth and all joint realizations
    for T in (0,1):
        priorT = post1 if T==1 else 1-post1
        # build per-signal outcome distribution in world T
        per = []
        for (a,r) in sig_specs:
            match = a  # prob outcome matches truth given arrival
            per.append({
                'absent': 1-r,
                'pos': r*(match if T==1 else 1-match),   # outcome +1
                'neg': r*((1-match) if T==1 else match), # outcome -1... careful: pos/neg relative to '1' reading
            })
        # enumerate patterns
        for combo in product(('absent','pos','neg'), repeat=n):
            probT = priorT
            for i,st in enumerate(combo):
                probT *= per[i][st]
            if probT == 0: continue
            # posterior of T=1 given this pattern: need pattern prob in both worlds
            def pat_prob(Tx):
                pp = F(1)
                for i,st in enumerate(combo):
                    a,r = sig_specs[i]
                    if st=='absent': pp *= (1-r)
                    elif st=='pos': pp *= r*(a if Tx==1 else 1-a)
                    else: pp *= r*((1-a) if Tx==1 else a)
                return pp
            l1, l0 = pat_prob(1), pat_prob(0)
            num = post1*l1
            den = num + (1-post1)*l0
            if den == 0: continue
            pp1 = num/den
            acc += probT*max(pp1, 1-pp1)
    return acc

def analyze():
    rows=[]
    for zname, rz in (('z0',F(0)),('z1',F(1,2)),('z2',F(7,10))):
        for k in range(3):
            post = post_T1_given_count(k)
            accs = enum_final_acc_exact(post, [(qf, rz)])
            accb = enum_final_acc_exact(post, [(qf, rz), (q, F(1))])
            delta = accb - c - accs
            rows.append(dict(z=zname,k=k,acc_skip=str(accs),acc_buy=str(accb),delta=str(delta),delta_float=float(delta)))
    return rows

if __name__ == '__main__':
    for r in analyze():
        print(f"{r['z']} k={r['k']}: acc_skip={r['acc_skip']} acc_buy={r['acc_buy']} delta={r['delta']} = {r['delta_float']:+.6f}")
