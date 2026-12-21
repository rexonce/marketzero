#!/usr/bin/env python3
"""Causal validation of DeepLOB predictions as execution-outcome features. Research only."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def finite(x):
    try:return x is not None and np.isfinite(float(x))
    except Exception:return False

def open_rows(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt',errors='ignore') as f:
        for line in f:
            try:yield json.loads(line)
            except:pass

def load_predictions(path,max_age_ms=5000):
    z=np.load(path,allow_pickle=True)
    syms=[str(x) for x in z['symbol']];times=z['event_time_ms'];sid=z['symbol_id']
    deep=z['deeplob_pred_bp'];ridge=z['ridge_pred_bp'];gru=z['gru_pred_bp']
    out={s:[] for s in syms}
    for i,s in enumerate(syms):
        idx=np.where(sid==i)[0];idx=idx[np.argsort(times[idx])]
        out[s]=[(int(times[j]),float(deep[j]),float(ridge[j]),float(gru[j])) for j in idx]
    return {s:(np.array([x[0] for x in rows],dtype=np.int64),np.array([x[1:] for x in rows],dtype=float)) for s,rows in out.items()}

def join(episode_path,pred_path,max_age_ms):
    preds=load_predictions(pred_path,max_age_ms)
    rows=[];miss=0
    for r in open_rows(episode_path):
        if not finite(r.get('execution_savings_vs_taker_bps')):continue
        sym=str(r.get('symbol'))
        if sym not in preds or not len(preds[sym][0]):miss+=1;continue
        ts,xs=preds[sym];pos=int(np.searchsorted(ts,int(r['start_ms']),'right')-1)
        if pos<0:miss+=1;continue
        age=int(r['start_ms'])-int(ts[pos])
        if age<0 or age>max_age_ms:miss+=1;continue
        dl,ri,gr=xs[pos]
        q=dict(r);q['deeplob_pred_bp']=dl;q['sequence_ridge_pred_bp']=ri;q['gru_pred_bp']=gr;q['prediction_age_ms']=age
        sign=1.0 if q.get('side')=='buy' else -1.0
        q['deeplob_aligned_bp']=sign*dl;q['sequence_ridge_aligned_bp']=sign*ri;q['gru_aligned_bp']=sign*gr
        rows.append(q)
    return rows,miss

def masks(rows):
    starts=np.array([r['start_ms'] for r in rows],dtype=np.int64);ends=np.array([r['label_end_ms'] for r in rows],dtype=np.int64)
    order=np.argsort(starts,kind='stable');n=len(order)
    b1=starts[order[int(n*.6)]];b2=starts[order[int(n*.8)]]
    return ends<b1,(starts>=b1)&(ends<b2),starts>=b2

def design(rows,names,deep):
    x=np.array([[float((r.get('features') or {}).get(k,0.0)) for k in names] for r in rows],dtype=np.float64)
    if deep:
        x=np.column_stack([x,[r['deeplob_aligned_bp'] for r in rows],[r['gru_aligned_bp'] for r in rows],[r['sequence_ridge_aligned_bp'] for r in rows],[r['prediction_age_ms']/1000.0 for r in rows]])
    return x

def fit_eval(rows,names,deep):
    y=np.array([float(r['execution_savings_vs_taker_bps']) for r in rows],dtype=np.float64)
    x=design(rows,names,deep);train,val,test=masks(rows)
    scaler=StandardScaler().fit(x[train]);xs=scaler.transform(x)
    best=None
    for alpha in [0.1,1.0,10.0,100.0]:
        m=Ridge(alpha=alpha).fit(xs[train],y[train])
        score=float(np.mean((m.predict(xs[val])-y[val])**2)) if val.sum() else float('inf')
        if best is None or score<best[0]:best=(score,alpha,m)
    alpha,m=best[1],best[2];pred=m.predict(xs)
    ic=float(spearmanr(y[test],pred[test]).statistic) if test.sum()>3 and len(np.unique(pred[test]))>1 else None
    thresh=float(np.quantile(pred[val],.9)) if val.sum() else float('nan')
    sel=test&(pred>=thresh)
    return {'alpha':alpha,'test_rows':int(test.sum()),'ic':ic,'mse_test':float(np.mean((pred[test]-y[test])**2)),'baseline_mean_test':float(np.mean(y[test])),'selected':episode_stats(rows,sel),'baseline':episode_stats(rows,test),'pred':pred,'test_mask':test,'val_threshold':thresh}

def episode_stats(rows,mask):
    ys=[float(r['execution_savings_vs_taker_bps']) for r,m in zip(rows,mask) if m]
    fills=[bool(r['filled']) for r,m in zip(rows,mask) if m]
    return {'episodes':len(ys),'mean_execution_savings_vs_taker_bps':float(np.mean(ys)) if ys else None,'fill_rate':float(np.mean(fills)) if fills else None}

def block_stats(rows,mask,block_ms=600000,boot=1000):
    idx=np.flatnonzero(mask)
    if not len(idx):return {'uncertainty_available':False}
    times=np.array([rows[i]['start_ms'] for i in idx],dtype=np.int64);blocks=[];cur=[];bid=None
    for pos,t in zip(idx,times):
        b=int(t//block_ms)
        if bid is None or b!=bid:
            if cur:blocks.append(cur)
            cur=[];bid=b
        cur.append(pos)
    if cur:blocks.append(cur)
    vals=[]
    for block in blocks:
        ys=[float(rows[i]['execution_savings_vs_taker_bps']) for i in block]
        if ys:vals.append((len(ys),float(np.mean(ys))))
    if len(vals)<2:return {'uncertainty_available':False,'informative_time_block_count':len(vals)}
    rng=np.random.default_rng(7);means=[]
    for _ in range(boot):
        picked=[vals[rng.integers(0,len(vals))] for _ in vals]
        means.append(sum(n*m for n,m in picked)/sum(n for n,m in picked))
    lo,hi=np.quantile(means,[.025,.975]);return {'uncertainty_available':True,'informative_time_block_count':len(vals),'mean_ci95_moving_block':[float(lo),float(hi)],'bootstrap_prob_mean_positive':float(np.mean(np.array(means)>0))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('episodes');ap.add_argument('predictions');ap.add_argument('--out',required=True);ap.add_argument('--max-age-ms',type=int,default=5000);a=ap.parse_args()
    rows,miss=join(a.episodes,a.predictions,a.max_age_ms)
    if len(rows)<100:raise SystemExit('insufficient joined rows')
    names=sorted({k for r in rows for k in (r.get('features') or {})})
    base=fit_eval(rows,names,False);deep=fit_eval(rows,names,True)
    out={'event_type':'deeplob_execution_feature_validation','research_only':True,'live_trading_authorized':False,'joined_rows':len(rows),'unjoined_rows':miss,'feature_count_baseline':len(names),'causal_note':'DeepLOB rows are prior test predictions joined only at or before passive episode start; execution outcome models are refit chronologically with purged label boundaries','baseline_queue_only':{k:v for k,v in base.items() if k not in ('pred','test_mask')},'queue_plus_deeplob':{k:v for k,v in deep.items() if k not in ('pred','test_mask')},'policy_uncertainty':{'baseline_queue_only':block_stats(rows,base['test_mask']),'queue_plus_deeplob':block_stats(rows,deep['test_mask'])},'selected_policy_uncertainty':{'baseline_queue_only':block_stats(rows,base['test_mask']&(base['pred']>=base['val_threshold'])),'queue_plus_deeplob':block_stats(rows,deep['test_mask']&(deep['pred']>=deep['val_threshold']))}}
    payload=json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False);out['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(json.dumps(out,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
