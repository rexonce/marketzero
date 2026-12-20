#!/usr/bin/env python3
"""Join causal DeepLOB scores to passive execution episodes. Research only."""
import argparse,gzip,json,hashlib,datetime as dt
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def load_episodes(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    rows=[]
    with opener(path,'rt',encoding='utf8',errors='ignore') as f:
        for line in f:
            try:rows.append(json.loads(line))
            except:pass
    return rows

def finite(x):
    try:return np.isfinite(float(x))
    except:return False

def metrics(rows):
    ex=np.array([float(r['execution_savings_vs_taker_bps']) for r in rows if finite(r.get('execution_savings_vs_taker_bps'))],float)
    pv=np.array([float(r['passive_value_bps']) for r in rows if finite(r.get('passive_value_bps'))],float)
    fills=np.array([1.0 if r.get('filled') else 0.0 for r in rows],float)
    return {'episodes':len(rows),'execution_label_coverage':float(len(ex)/len(rows)) if rows else 0.0,'fill_rate':float(fills.mean()) if len(fills) else None,'mean_execution_savings_vs_taker_bps':float(ex.mean()) if len(ex) else None,'mean_passive_value_bps':float(pv.mean()) if len(pv) else None}

def bootstrap_mean(rows,block_seconds=600,samples=1000):
    if not rows:return {'uncertainty_available':False}
    rows=sorted(rows,key=lambda r:r['start_ms'])
    block_ms=block_seconds*1000
    blocks=[];cur=[];bid=None
    for r in rows:
        b=r['start_ms']//block_ms
        if bid is None or b!=bid:
            if cur:blocks.append(cur)
            cur=[];bid=b
        cur.append(float(r['execution_savings_vs_taker_bps']))
    if cur:blocks.append(cur)
    blocks=[np.array(b,float) for b in blocks if np.isfinite(b).any()]
    if len(blocks)<2:return {'uncertainty_available':False,'informative_time_block_count':len(blocks)}
    rng=np.random.default_rng(42);means=[]
    for _ in range(samples):
        vals=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])
        means.append(float(np.nanmean(vals)))
    return {'uncertainty_available':True,'informative_time_block_count':len(blocks),'mean_ci95_moving_block':[float(x) for x in np.quantile(means,[.025,.975])],'bootstrap_prob_mean_positive':float(np.mean(np.array(means)>0))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('episodes')
    ap.add_argument('predictions')
    ap.add_argument('--out',required=True)
    ap.add_argument('--max-age-ms',type=int,default=5000)
    args=ap.parse_args()
    z=np.load(args.predictions,allow_pickle=True)
    syms=[str(x) for x in z['symbol']]
    times=z['event_time_ms'];sid=z['symbol_id'];deep=z['deeplob_pred_bp'];ridgep=z['ridge_pred_bp'];grup=z['gru_pred_bp']
    pred_rows={s:[] for s in syms}
    for i,s in enumerate(syms):
        m=np.where(sid==i)[0]
        order=m[np.argsort(times[m])]
        pred_rows[s]=[(int(times[j]),float(deep[j]),float(ridgep[j]),float(grup[j])) for j in order]
    joined=[];miss=0
    for r in load_episodes(args.episodes):
        sym=r.get('symbol');xs=pred_rows.get(sym)
        if not xs:miss+=1;continue
        ts=np.array([x[0] for x in xs],dtype=np.int64)
        pos=int(np.searchsorted(ts,int(r['start_ms']),'right')-1)
        if pos<0:miss+=1;continue
        age=int(r['start_ms'])-int(ts[pos])
        if age<0 or age>args.max_age_ms:miss+=1;continue
        dl,ri,gr=xs[pos][1:]
        q=dict(r);q['deeplob_pred_bp']=dl;q['sequence_ridge_pred_bp']=ri;q['gru_pred_bp']=gr;q['prediction_age_ms']=age
        q['directionally_aligned_deeplob_bp']=dl if q.get('side')=='buy' else -dl
        joined.append(q)
    valid=[r for r in joined if finite(r.get('execution_savings_vs_taker_bps'))]
    out={'event_type':'deeplob_passive_execution_join','research_only':True,'live_trading_authorized':False,'created_utc':dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z'),'episodes_path':args.episodes,'predictions_path':args.predictions,'max_prediction_age_ms':args.max_age_ms,'input_test_episode_rows':len(load_episodes(args.episodes)),'joined_rows':len(joined),'unjoined_rows':miss,'join_note':'latest sequence prediction at or before episode start; no future prediction used','overall':metrics(valid)}
    for key in ['directionally_aligned_deeplob_bp','deeplob_pred_bp','score_ridge_execution_savings']:
        vals=[];ex=[];pv=[];fl=[]
        for r in valid:
            if finite(r.get(key)):
                vals.append(float(r[key]));ex.append(float(r['execution_savings_vs_taker_bps']));pv.append(float(r.get('passive_value_bps',np.nan)));fl.append(1.0 if r.get('filled') else 0.0)
        if len(vals)>10 and len(set(vals))>1:
            out[key+'_relations']={'rows':len(vals),'execution_savings_ic':float(spearmanr(vals,ex).statistic),'passive_value_ic':float(spearmanr(vals,pv).statistic),'fill_ic':float(spearmanr(vals,fl).statistic)}
    pos=[r for r in valid if r.get('directionally_aligned_deeplob_bp',0)>0]
    neg=[r for r in valid if r.get('directionally_aligned_deeplob_bp',0)<=0]
    out['sign_alignment']={'positive':metrics(pos),'negative':metrics(neg)}
    # Strictly out-of-time inside the overlap: choose thresholds only on the first half, evaluate on the second.
    ordered=sorted(valid,key=lambda r:r['start_ms'])
    if len(ordered)>=100:
        cut=ordered[len(ordered)//2]['start_ms'];train=[r for r in ordered if r['start_ms']<cut];test=[r for r in ordered if r['start_ms']>=cut]
        athr=float(np.quantile([r['directionally_aligned_deeplob_bp'] for r in train],0.8))
        rthr=float(np.quantile([r['score_ridge_execution_savings'] for r in train],0.5))
        sel=[r for r in test if r['directionally_aligned_deeplob_bp']>=athr and float(r['score_ridge_execution_savings'])>=rthr]
        base=[r for r in test]
        out['out_of_time_policy_probe']={'threshold_selection':'first half only; exploratory, not forward validation','train_rows':len(train),'test_rows':len(test),'alignment_threshold':athr,'ridge_execution_threshold':rthr,'baseline':metrics(base),'selected':metrics(sel),'selected_bootstrap':bootstrap_mean(sel)}
        out['out_of_time_policy_probe']['baseline_bootstrap']=bootstrap_mean(base)
    bysym={}
    for sym in sorted(set(r['symbol'] for r in valid)):
        rows=[r for r in valid if r['symbol']==sym]
        bysym[sym]=metrics(rows)
        if len(rows)>10:
            aa=[r['directionally_aligned_deeplob_bp'] for r in rows];ee=[float(r['execution_savings_vs_taker_bps']) for r in rows]
            bysym[sym]['alignment_execution_ic']=float(spearmanr(aa,ee).statistic)
    out['by_symbol']=bysym
    payload=json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False)
    out['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    p=Path(args.out);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(out,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
