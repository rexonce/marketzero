"""Per-context C/B/G computation for candidate DEV-ST-VOI-1 model — DESIGN ANALYSIS ONLY."""
import os as _os
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'enumerate_candidate.py')).read().split('print("=== Candidate')[0])
from math import comb

def analyze(p0, n0, q, qf, r1, r0, c, w_z1=0.5, eps=0.05):
    def kprob(k):
        return sum(0.5*comb(n0,k)*(p0**k*(1-p0)**(n0-k) if T==1 else (1-p0)**k*p0**(n0-k)) for T in (0,1))
    out={}
    for z,rz in ((1,r1),(0,r0)):
        hs=[]
        for k in range(n0+1):
            post=prefix_posterior(k); ph=max(post,1-post)
            accs=exact_final_acc(post,[(qf,rz)])
            accb=exact_final_acc(post,[(qf,rz),(q,1.0)])
            d=accb-c-accs
            hs.append(dict(k=k,mass=kprob(k),ph=ph,delta=d))
        out[z]=hs
    res={}
    G_tot=B_star_tot=C_star_tot=0.0
    for z in (1,0):
        hs=out[z]
        mu=sum(h['mass']*h['delta'] for h in hs)
        Emaxpos=sum(h['mass']*max(h['delta'],0) for h in hs)
        G=Emaxpos-max(mu,0)
        # g* = buy iff delta>0 ; rho, E[g d]
        for name,rule in (('g*',lambda d:d>0),('always',lambda d:True),('never',lambda d:False)):
            pass
        gstar=[h['delta']>0 for h in hs]
        rho=sum(h['mass']*g for h,g in zip(hs,gstar))
        Egd=sum(h['mass']*g*h['delta'] for h,g in zip(hs,gstar))
        B=Egd-max(mu,0)
        C=B+ (max(mu,0)-rho*mu)  # C_g - B_g = max(mu,0) - rho*mu
        w = w_z1 if z==1 else 1-w_z1
        res[z]=dict(mu=round(mu,4),G=round(G,4),B_star=round(B,4),C_star=round(C,4),rho=round(rho,3),w=w)
        G_tot+=w*G; B_star_tot+=w*B; C_star_tot+=w*C
        # diversity masses
        mpos=sum(h['mass'] for h in hs if h['delta']>eps)
        mneg=sum(h['mass'] for h in hs if h['delta']<-eps)
        res[z]['m_pos']=round(mpos,3); res[z]['m_neg']=round(mneg,3); res[z]['bound']=round(min(mpos,mneg)*eps,4)
    return res,dict(G=round(G_tot,4),B_star=round(B_star_tot,4),C_star=round(C_star_tot,4))

for (r1,label) in ((0.9,'base r1=0.9'),(0.5,'r1=0.5'),(0.7,'r1=0.7')):
    res,tot=analyze(0.7,2,0.9,0.85,r1,0.0,0.15)
    print(f"--- {label} ---")
    for z in (1,0): print(f" Z={z}:",res[z])
    print(" weighted totals:",tot)
