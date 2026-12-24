"""Scan richer r-grid for natural g_H/g* divergence — DESIGN ANALYSIS ONLY."""
import os as _os
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'enumerate_candidate.py')).read().split('print("=== Candidate')[0])
from math import comb
p0,n0,q,qf,c=0.7,2,0.9,0.85,0.15
def kprob(k):
    return sum(0.5*comb(n0,k)*(p0**k*(1-p0)**(n0-k) if T==1 else (1-p0)**k*p0**(n0-k)) for T in (0,1))
print("scanning r in {0.0,0.2,...,1.0}, c=0.15:")
for rz in [i/10 for i in range(0,11)]:
    line=[]
    for k in range(n0+1):
        post=prefix_posterior(k); ph=max(post,1-post)
        accs=exact_final_acc(post,[(qf,rz)])
        accb=exact_final_acc(post,[(qf,rz),(q,1.0)])
        d=accb-c-accs
        gH=(1-rz)*max(q-ph,0)>c; gs=d>0
        line.append(f"k{k}:d={d:+.3f},gH{int(gH)}/g*{int(gs)}{'!' if gH!=gs else ''}")
    print(f" r={rz:.1f}: "+"  ".join(line))
