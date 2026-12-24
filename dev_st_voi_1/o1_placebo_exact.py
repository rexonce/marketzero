"""
O1 exact placebo-content quantities for g_H — independent exact-fraction route.
DESIGN ANALYSIS ONLY.
In placebo world P: message M~ drawn from the predictive marginal of the real
message given (x,h), independent of truth given h. Continuation f_I* treats it
as a real accuracy-q message (shared, channel-blind).
Computes per purchase-cell: actual post-purchase accuracy in P, hence W, J, H_P
components exactly as mentor's algebra predicts (W=0.112, J=0.0875, H_P=0.0245
are mentor's values to cross-check).
"""
from fractions import Fraction as F
from itertools import product
from math import comb

p0=F(7,10); q=F(9,10); qf=F(17,20); c=F(3,20); n0=2

def post_T1(k):
    l1=p0**k*(1-p0)**(n0-k); l0=(1-p0)**k*p0**(n0-k)
    return l1/(l1+l0)

def kprob(k):
    return F(1,2)*comb(n0,k)*(p0**k*(1-p0)**(n0-k) + (1-p0)**k*p0**(n0-k))

def placebo_acc(post, rz):
    """actual accuracy in placebo world after purchase, for posterior `post`,
    free signal (qf, rz), placebo message treated as real by f.
    Enumerate T, free arr/outcome, placebo outcome.
    Placebo outcome distribution depends only on h: P(M~=1) = post*q+(1-post)*(1-q).
    Agent posterior computed believing message is real (acc q)."""
    pm1 = post*q + (1-post)*(1-q)   # placebo marginal P(M~=1|h)
    total = F(0)
    for T in (0,1):
        priorT = post if T==1 else 1-post
        # free signal outcomes in world T
        for arr in (0,1):
            p_arr = rz if arr else 1-rz
            if p_arr==0: continue
            fs_states = [None]
            if arr:
                fs_states=[1,0]
            for fs in fs_states:
                if arr:
                    match = (fs==T)
                    p_fs = qf if match else 1-qf
                else:
                    p_fs = F(1)
                for m in (1,0):
                    # placebo outcome prob (indep of T given h)
                    p_m = pm1 if m==1 else 1-pm1
                    prob = priorT*p_arr*p_fs*p_m
                    if prob==0: continue
                    # agent belief: posterior over T=1 given history h (post),
                    # free signal outcome fs (if arrived, acc qf), message m believed acc q
                    num = post; den0 = 1-post
                    if arr:
                        if fs==1: num*=qf; den0*=(1-qf)
                        else: num*=(1-qf); den0*=qf
                    # message believed real:
                    if m==1: num*=q; den0*=(1-q)
                    else: num*=(1-q); den0*=q
                    bel = num/(num+den0)
                    decision = 1 if bel>=F(1,2) else 0
                    correct = 1 if decision==T else 0
                    total += prob*correct
    return total

# purchase cells for g_H: z0/k1 (r=0) and z1/k1 (r=1/2). k=1 -> post=1/2.
W_num=F(0); J_num=F(0); HP_num=F(0)
print("placebo accuracies in purchase cells (k=1, post=1/2):")
for zname,rz,wt in (('z0',F(0),F(1,3)),('z1',F(1,2),F(1,3))):
    post=F(1,2)
    accP = placebo_acc(post, rz)
    # real-world accuracy in same cell:
    # from o1_exact_fractions: acc_buy=9/10 both cells; acc_skip differs
    accI = F(9,10)
    # skip accuracy in real world (no purchase) for reference:
    mass = wt*kprob(1)
    print(f" {zname}: placebo acc_buy_P = {accP} = {float(accP):.6f}  (real acc_buy_I = 0.9)  weight-mass={float(mass):.4f}")
