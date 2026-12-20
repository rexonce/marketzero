#!/usr/bin/env python3
"""Score the frozen capacity-aware execution model on the pre-registered forward hour."""
import gzip,json,hashlib,datetime as dt,sys
from pathlib import Path
import numpy as np

REPO='/home/ubuntu/repos/marketzero-queue-execution'
sys.path.insert(0,REPO)
from scripts.validate_binance_queue_fill_prediction import simulate_streaming_segments,prepare_frame,load_depth_rows,load_stream_rows,materialize_plain_paths,path_start_ms

FREEZE=Path('/home/ubuntu/repos/marketzero/artifacts/execution_capacity_forward_freeze.jsonl')
STREAM=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/execution_capacity_forward_evaluations.jsonl')
EP_OUT=Path('/tmp/execution_capacity_forward_hour21_episodes.jsonl.gz')

def read_freeze():
    rows=[]
    for line in FREEZE.open():
        rows.append(json.loads(line))
    base=next(r for r in rows if r['event_type']=='execution_capacity_forward_freeze')
    amendments=[r for r in rows if r['event_type']=='execution_capacity_forward_freeze_amendment']
    return base,amendments

def weighted_bootstrap(rows,selected,block_seconds=600,samples=2000,seed=19):
    rows=sorted(rows,key=lambda r:(int(r['start_ms']),r['symbol'],r['side']))
    starts=np.array([int(r['start_ms']) for r in rows],dtype=np.int64)
    y=np.array([float(r['execution_savings_vs_taker_bps']) if r.get('execution_savings_vs_taker_bps') is not None else np.nan for r in rows])
    w=np.array([float(r['features']['queue_ahead_notional']) for r in rows])
    unique=sorted(set(int(x) for x in starts))
    if not unique:return {'error':'no rows'}
    segments=[];cur=[unique[0]];max_gap_ms=45_000
    for ts in unique[1:]:
        if ts-cur[-1]<=max_gap_ms:cur.append(ts)
        else:segments.append(cur);cur=[ts]
    segments.append(cur)
    blocks=[];block_ms=block_seconds*1000
    for seg in segments:
        pos=0
        while pos<len(seg):
            endpos=pos;endtime=seg[pos]+block_ms
            while endpos<len(seg) and seg[endpos]<endtime:endpos+=1
            times=set(seg[pos:endpos]);idx=np.flatnonzero(np.isin(starts,list(times)))
            if len(idx):blocks.append(idx)
            pos=endpos
    rng=np.random.default_rng(seed);capmeans=[];eqmeans=[]
    for _ in range(samples):
        sample=np.concatenate([blocks[int(rng.integers(0,len(blocks)))] for _ in range(len(blocks))])
        sel=sample[selected[sample]]
        vals=y[sel];weights=w[sel];finite=np.isfinite(vals)
        if not finite.any() or np.sum(weights[finite])<=0:continue
        capmeans.append(float(np.sum(vals[finite]*weights[finite])/np.sum(weights[finite])))
        eqmeans.append(float(np.mean(vals[finite])))
    def ci(a):return [float(np.quantile(a,.025)),float(np.quantile(a,.975))] if len(a) else None
    return {'time_block_count':len(blocks),'bootstrap_samples_used':len(capmeans),'capacity_weighted_ci95':ci(capmeans),'capacity_weighted_prob_positive':float(np.mean(np.array(capmeans)>0)) if capmeans else None,'equal_weight_ci95_same_blocks':ci(eqmeans),'max_continuous_start_gap_seconds':45.0}

def main():
    base,amendments=read_freeze()
    paths=[]
    for name in ('binance_execution_stream_20261216_21.jsonl','binance_execution_stream_20261216_22.jsonl'):
        plain=STREAM/name
        compressed=STREAM/(name+'.gz')
        if plain.exists():paths.append(plain)
        elif compressed.exists():paths.append(compressed)
        else:paths.append(plain)
    missing=[str(p) for p in paths if not p.exists()]
    if missing:raise SystemExit('missing '+repr(missing))
    plain=sorted(materialize_plain_paths(paths),key=path_start_ms)
    def segments():
        for path in plain:
            _,trades=load_stream_rows([path]);depth=load_depth_rows([path]);yield depth,trades
    episodes=simulate_streaming_segments(segments(),30.0,60.0,60)
    frame,columns=prepare_frame(episodes,60)
    if frame.empty:raise SystemExit('no episodes')
    spec=base['model_spec'];keys=spec['feature_keys']
    data=[]
    for k in keys:
        data.append(frame[k].to_numpy(float) if k in frame else np.zeros(len(frame)))
    X=np.vstack(data).T
    mean=np.array(spec['scaler_mean']);scale=np.array(spec['scaler_scale']);coef=np.array(spec['coefficients'])
    score=((X-mean)/scale).dot(coef)+float(spec['intercept'])
    threshold=float(spec['validation_threshold'])
    rows=[]
    for i in range(len(frame)):
        f=frame.iloc[i]
        row={'symbol':f['symbol'],'side':f['side'],'start_ms':int(f['start_ms']),'event_ms':int(f['event_ms']),'label_end_ms':int(f['label_end_ms']),'split':'forward_test','filled':bool(f['filled']),'passive_value_bps':float(f['passive_value_bps']) if np.isfinite(f['passive_value_bps']) else None,'execution_savings_vs_taker_bps':float(f['execution_savings_vs_taker_bps']) if np.isfinite(f['execution_savings_vs_taker_bps']) else None,'features':{k:float(f[k]) if k in frame else 0.0 for k in keys},'score_capacity_ridge':float(score[i])}
        rows.append(row)
    EP_OUT.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(EP_OUT,'wt') as h:
        for r in rows:h.write(json.dumps(r,allow_nan=False)+'\n')
    finite=np.array([r['execution_savings_vs_taker_bps'] is not None for r in rows])
    selected=np.array([r['score_capacity_ridge']>=threshold for r in rows])
    selrows=[r for r,s in zip(rows,selected) if s]
    y=np.array([float(r['execution_savings_vs_taker_bps']) for r in selrows if r['execution_savings_vs_taker_bps'] is not None])
    w=np.array([float(r['features']['queue_ahead_notional']) for r in selrows if r['execution_savings_vs_taker_bps'] is not None])
    per=[]
    for sym in sorted(set(r['symbol'] for r in selrows)):
        rr=[r for r in selrows if r['symbol']==sym and r['execution_savings_vs_taker_bps'] is not None]
        if not rr:continue
        yy=np.array([float(r['execution_savings_vs_taker_bps']) for r in rr]);ww=np.array([float(r['features']['queue_ahead_notional']) for r in rr])
        per.append({'symbol':sym,'episodes':len(rr),'equal_weight_mean_bp':float(yy.mean()),'capacity_weighted_mean_bp':float(np.sum(yy*ww)/np.sum(ww)),'visible_queue_sum_usd':float(ww.sum())})
    boot=weighted_bootstrap(rows,selected)
    result={'event_type':'execution_capacity_forward_evaluation','research_only':True,'live_trading_authorized':False,'evaluated_utc':dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z'),'freeze_sha256':base['sha256'],'amendment_sha256s':[r['sha256'] for r in amendments],'forward_target_hour_utc':base['forward_target_hour_utc'],'episode_rows':len(rows),'finite_execution_label_rows':int(finite.sum()),'selected':{'episodes':len(selrows),'coverage':float(len(selrows)/len(rows)),'fill_rate':float(np.mean([r['filled'] for r in selrows])) if selrows else None,'equal_weight_mean_execution_savings_vs_taker_bps':float(y.mean()) if len(y) else None,'capacity_weighted_mean_execution_savings_vs_taker_bps':float(np.sum(y*w)/np.sum(w)) if len(y) and w.sum() else None,'capacity_proxy_dollar_savings':float(np.sum(y*w)/1e4) if len(y) else None,'total_visible_queue_usd':float(w.sum()) if len(y) else None,'median_visible_queue_usd':float(np.median(w)) if len(y) else None},'bootstrap':boot,'per_symbol':per,'episodes_export':str(EP_OUT)}
    payload=json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False);result['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as h:h.write(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
