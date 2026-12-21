#!/usr/bin/env python3
import gzip,json,sys
import numpy as np
from collections import defaultdict
p=sys.argv[1]
policy=[]; ctrl=[]
with gzip.open(p,'rt') as f:
 for line in f:
  r=json.loads(line)
  if r.get('record_type')=='policy_outcome': policy.append(r)
  elif r.get('record_type')=='controller_step': ctrl.append(r)
# primary per-program D
errs=defaultdict(lambda: defaultdict(list))
semerr=defaultdict(dict)
for r in policy:
 if r['episode']>=72:
  errs[(r['program'],'policy',r['semantic_policy'])]['x'].append(r['final_noisy_nrmse'])
  semerr[(r['program'],r['episode'])][r['semantic_policy']]=r
for r in ctrl:
 if r['episode']>=72: errs[(r['program'],r['controller'])]['x'].append(r['error'])
Ds=[]; Ss=[]; Gs=[]; noiseless_d=[]
for program in range(64):
 u=np.mean(errs[(program,'uniform_random')]['x']); m=np.mean(errs[(program,'meta_epsilon')]['x'])
 sw=np.mean(errs[(program,'sweep_then_greedy')]['x']); o=np.mean(errs[(program,'oracle_best_fixed')]['x'])
 Ds.append(u-m); Ss.append(sw-m); Gs.append(m-o)
 # noiseless mapping for actual controller rows
 vals=[]
 rows=[r for r in ctrl if r['program']==program and r['controller'] in {'uniform_random','meta_epsilon'} and r['episode']>=72]
 nerr=defaultdict(list)
 for r in rows:
  nerr[r['controller']].append(semerr[(program,r['episode'])][r['semantic_policy']]['noiseless_normalized_rmse'])
 noiseless_d.append(np.mean(nerr['uniform_random'])-np.mean(nerr['meta_epsilon']))

def desc(x):
 x=np.array(x); return {'mean':float(x.mean()),'sd':float(x.std(ddof=1)),'median':float(np.median(x)),'q10':float(np.quantile(x,.1)),'q90':float(np.quantile(x,.9)),'min':float(x.min()),'max':float(x.max()),'positive':int(np.sum(x>0)),'above_margin':int(np.sum(x>.005)),'negative':int(np.sum(x<0))}
# learning curve regret averaged by 12 episode blocks
blocks=[]
for lo in range(0,96,12):
 row={'episodes':f'{lo}-{lo+11}'}
 for c in ['uniform_random','meta_epsilon','sweep_then_greedy','fixed_label0']:
  regrets=[]
  for program in range(64):
   mr=[]; orr=[]
   for r in ctrl:
    if r['program']==program and r['episode']>=lo and r['episode']<lo+12 and r['controller']==c: mr.append(r['error'])
   # oracle controller rows error directly
   for r in ctrl:
    if r['program']==program and r['episode']>=lo and r['episode']<lo+12 and r['controller']=='oracle_best_fixed': orr.append(r['error'])
   regrets.append(np.mean(mr)-np.mean(orr))
  row[c]=float(np.mean(regrets))
 blocks.append(row)
out={'research_only':True,'descriptive_post_hoc_not_confirmatory':True,'uniform_minus_meta_final_quarter_distribution':desc(Ds),'sweep_minus_meta_final_quarter_distribution':desc(Ss),'meta_minus_oracle_gap_distribution':desc(Gs),'noiseless_uniform_minus_meta_distribution':desc(noiseless_d),'mean_regret_12_episode_blocks':blocks}
print(json.dumps(out,indent=2))
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(json.dumps(out, indent=2) + "\n")
