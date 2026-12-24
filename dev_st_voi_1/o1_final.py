"""O1 numerical candidate: 3 channel states, exact enumeration, full certificate. DESIGN ANALYSIS ONLY."""
import os as _os
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'enumerate_candidate.py')).read().split('print("=== Candidate')[0])
from math import comb
import json

p0,n0,q,qf,c=0.7,2,0.9,0.85,0.15
states=[('z0',0.0,1/3),('z1',0.5,1/3),('z2',0.7,1/3)]  # name, r, context weight
eps=0.05

def kprob(k):
    return sum(0.5*comb(n0,k)*(p0**k*(1-p0)**(n0-k) if T==1 else (1-p0)**k*p0**(n0-k)) for T in (0,1))

out={};histories=[]
for zn,rz,w in states:
    hs=[]
    for k in range(n0+1):
        post=prefix_posterior(k); ph=max(post,1-post)
        accs=exact_final_acc(post,[(qf,rz)])
        accb=exact_final_acc(post,[(qf,rz),(q,1.0)])
        d=round(accb-c-accs,6)
        gH=bool((1-rz)*max(q-ph,0)>c); gs=bool(d>0)
        m=round(kprob(k),6)
        h=dict(z=zn,k=k,mass=m,p_h=round(ph,4),r=rz,delta=d,gH=gH,gstar=gs,disagree=gH!=gs)
        hs.append(h);histories.append(h)

cert={}
G_t=B_t=C_t=0.0; dis_mass=0.0; vloss=0.0
for zn,rz,w in states:
    hs=[h for h in histories if h['z']==zn]
    mu=sum(h['mass']*h['delta'] for h in hs)
    Emaxpos=sum(h['mass']*max(h['delta'],0) for h in hs)
    G=Emaxpos-max(mu,0)
    rho=sum(h['mass']*h['gstar'] for h in hs)
    Egd=sum(h['mass']*h['gstar']*h['delta'] for h in hs)
    B=Egd-max(mu,0); C=B+(max(mu,0)-rho*mu)
    mpos=sum(h['mass'] for h in hs if h['delta']>eps)
    mneg=sum(h['mass'] for h in hs if h['delta']<-eps)
    # same for gH
    rhoH=sum(h['mass']*h['gH'] for h in hs)
    EgdH=sum(h['mass']*h['gH']*h['delta'] for h in hs)
    BH=EgdH-max(mu,0); CH=BH+(max(mu,0)-rhoH*mu)
    cert[zn]=dict(weight=w,mu=round(mu,4),G=round(G,4),B_star=round(B,4),C_star=round(C,4),B_H=round(BH,4),C_H=round(CH,4),m_pos=round(mpos,3),m_neg=round(mneg,3),bound_G_min=round(min(mpos,mneg)*eps,4) if min(mpos,mneg)>0 else 0.0)
    G_t+=w*G;B_t+=w*B;C_t+=w*C
    for h in hs:
        if h['disagree']: dis_mass+=w*h['mass']; vloss+=w*h['mass']*abs(h['delta'])

res=dict(
 model=dict(p0=p0,n0=n0,q=q,qf=qf,c=c,channel_states=[(zn,rz) for zn,rz,_ in states],eps=eps),
 histories=histories,
 per_context=cert,
 weighted=dict(G=round(G_t,4),B_star=round(B_t,4),C_star=round(C_t,4)),
 gH_vs_gstar=dict(disagreement_mass=round(dis_mass,4),value_weighted_loss=round(vloss,5)),
)
json.dump(res,open('/home/ubuntu/voi1_design/o1_certificate.json','w'),indent=1)
print(json.dumps(res['per_context'],indent=1))
print('weighted:',res['weighted'])
print('gH vs g*:',res['gH_vs_gstar'])
for h in histories:
    print(h['z'],h['k'],'d=%+.4f'%h['delta'],'gH',int(h['gH']),'g*',int(h['gstar']),'DISAGREE' if h['disagree'] else '')
