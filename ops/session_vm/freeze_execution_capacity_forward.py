#!/usr/bin/env python3
"""Freeze the hour-21 forward execution-capacity test before scoring hour 21."""
import gzip,json,hashlib,datetime as dt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
SRC='/home/ubuntu/repos/marketzero/artifacts/binance_queue_fill_prediction_all_episodes_deeplob12_16_20.jsonl.gz'
OUT='/home/ubuntu/repos/marketzero/artifacts/execution_capacity_forward_freeze.jsonl'
rows=[]
with gzip.open(SRC,'rt') as f:
 for line in f:rows.append(json.loads(line))
keys=sorted(rows[0]['features'])
def arr(split):
 rr=[r for r in rows if r['split']==split]
 X=np.array([[float(r['features'].get(k) or 0) for k in keys] for r in rr],float)
 y=np.array([float(r['execution_savings_vs_taker_bps']) for r in rr],float)
 w=np.array([float(r['features']['queue_ahead_notional']) for r in rr],float)
 return rr,X,y,w
tr,Xtr,ytr,wtr=arr('train');va,Xva,yva,wva=arr('validation');te,Xte,yte,wte=arr('test')
sc=StandardScaler().fit(Xtr)
sw=wtr/np.mean(wtr)
model=Ridge(alpha=10.0).fit(sc.transform(Xtr),ytr,sample_weight=sw)
pv=model.predict(sc.transform(Xva));pt=model.predict(sc.transform(Xte))
threshold=float(np.quantile(pv,0.9))
def stats(mask,y,w):
 return {'episodes':int(mask.sum()),'equal_weight_mean_bp':float(y[mask].mean()),'capacity_weighted_mean_bp':float(np.sum(y[mask]*w[mask])/np.sum(w[mask])),'capacity_proxy_dollar_savings':float(np.sum(y[mask]*w[mask])/1e4),'total_visible_queue_usd':float(np.sum(w[mask])),'median_visible_queue_usd':float(np.median(w[mask]))}
row={
 'event_type':'execution_capacity_forward_freeze','research_only':True,'live_trading_authorized':False,
 'frozen_utc':dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z'),
 'forward_target_hour_utc':'2026-12-16T21:00:00Z/2026-12-16T22:00:00Z',
 'model_spec':{'type':'ridge','alpha':10.0,'sample_weight':'raw_visible_queue_ahead_notional','feature_keys':keys,'scaler_mean':sc.mean_.tolist(),'scaler_scale':sc.scale_.tolist(),'coefficients':model.coef_.tolist(),'intercept':float(model.intercept_),'selection':'score >= 90th percentile of validation scores','validation_threshold':threshold},
 'selection_diagnostics':{'validation':stats(pv>=threshold,yva,wva),'development_test_hour20':stats(pt>=threshold,yte,wte)},
 'primary_forward_metrics':['capacity_weighted_mean_execution_savings_vs_taker_bps','equal_weight_mean_execution_savings_vs_taker_bps','moving_block_bootstrap_capacity_weighted_ci95','per_symbol_concentration'],
 'pre_registered_interpretation':'positive capacity-weighted mean with CI excluding zero is required; equal-episode positivity alone is insufficient; because visible queue is only a proxy, dollar savings is a relative capacity proxy rather than executable PnL',
 'source_episodes_sha256':hashlib.sha256(open(SRC,'rb').read()).hexdigest(),
 'development_hours_utc':['2026-12-16T16:00:00Z','2026-12-16T17:00:00Z','2026-12-16T18:00:00Z','2026-12-16T19:00:00Z','2026-12-16T20:00:00Z'],
}
payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
with open(OUT,'a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps({'sha256':row['sha256'],'threshold':threshold,'validation':row['selection_diagnostics']['validation'],'development_test_hour20':row['selection_diagnostics']['development_test_hour20']},indent=2))
