#!/usr/bin/env python3
"""Causal leveraged-ETF close-reset pressure estimates from official Direxion holdings and tokenized underlying quotes. Research only."""
import argparse,gzip,json,os,hashlib,datetime as dt
from pathlib import Path
HOLD=Path('/home/ubuntu/repos/marketzero/artifacts/leveraged_etf_official_holdings_snapshots.jsonl')
STREAM=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/leverage_reset_pressure_estimates.jsonl')
# fund -> tokenized underlying perpetual symbol
MAP={
 'MUU':'MUUSDT','MUD':'MUUSDT','AMUU':'AMDUSDT','AMDD':'AMDUSDT','MRVU':'MRVLUSDT',
 'GGLL':'GOOGLUSDT','GGLS':'GOOGLUSDT','TSLL':'TSLAUSDT','TSLS':'TSLAUSDT','NVDU':'NVDAUSDT','NVDD':'NVDAUSDT'
}
def parse_time(s):
    if s.endswith('Z'):s=s[:-1]+'+00:00'
    x=dt.datetime.fromisoformat(s)
    return x if x.tzinfo else x.replace(tzinfo=dt.timezone.utc)
def utc(x):return x.astimezone(dt.timezone.utc).isoformat().replace('+00:00','Z')
def stream_file(day,hour):
    base=STREAM/f'binance_execution_stream_{day}_{hour:02d}.jsonl'
    if base.exists():return base
    gz=Path(str(base)+'.gz')
    return gz if gz.exists() else None
def nearest_quote(symbol,target):
    day=target.strftime('%Y%m%d');p=stream_file(day,target.hour)
    if not p:return None
    tar=target.timestamp()*1000;best=None
    op=gzip.open if str(p).endswith('.gz') else open
    needle=f'"symbol":"{symbol}"'
    with op(p,'rt',errors='ignore') as f:
        for line in f:
            if needle not in line:continue
            try:r=json.loads(line)
            except:continue
            if r.get('symbol')!=symbol or r.get('event')!='bookTicker':continue
            d=r.get('data') or {}
            try:t=int(d.get('E') or 0);mid=(float(d['b'])+float(d['a']))/2
            except:continue
            if abs(t-tar)<=60000 and (best is None or abs(t-tar)<abs(best[0]-tar)):best=(t,mid,float(d['b']),float(d['a']))
    if not best:return None
    return {'event_time_ms':best[0],'mid':best[1],'bid':best[2],'ask':best[3],'age_ms':int(tar-best[0])}
def latest_holdings(evaltime,allow_future=False):
    rows=[]
    for line in HOLD.open(errors='ignore'):
        try:r=json.loads(line)
        except:continue
        try:t=parse_time(r['captured_utc'])
        except:continue
        if allow_future or t<=evaltime:rows.append((t,r))
    return max(rows,key=lambda x:x[0])[1] if rows else None
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--eval-utc',required=True);ap.add_argument('--out',default=str(OUT));ap.add_argument('--allow-future-holdings-capture',action='store_true');a=ap.parse_args()
    evaltime=parse_time(a.eval_utc).astimezone(dt.timezone.utc)
    hold=latest_holdings(evaltime,a.allow_future_holdings_capture)
    if not hold:raise SystemExit('no holdings before eval')
    prior_close=(evaltime-dt.timedelta(days=1)).replace(hour=21,minute=0,second=0,microsecond=0)
    underlyings=sorted(set(MAP.values()))
    baseq={u:nearest_quote(u,prior_close) for u in underlyings}
    nowq={u:nearest_quote(u,evaltime) for u in underlyings}
    groups={}
    for fund,underlying in MAP.items():
        x=(hold.get('symbols') or {}).get(fund) or {}
        if 'net_assets_usd' not in x or not x.get('signed_total_exposure_ratio'):continue
        L=float(x['signed_total_exposure_ratio']);coef=L*(L-1.0)
        groups.setdefault(underlying,[]).append({'fund':fund,'net_assets_usd':float(x['net_assets_usd']),'leverage':L,'rebalance_coefficient':coef,'aum_coefficient_usd':coef*float(x['net_assets_usd'])})
    outgroups={}
    for underlying,funds in sorted(groups.items()):
        b=baseq.get(underlying);n=nowq.get(underlying)
        if not b or not n:
            outgroups[underlying]={'funds':funds,'coverage':'missing_quote','base_quote':b,'eval_quote':n};continue
        r=n['mid']/b['mid']-1.0
        demand=sum(f['rebalance_coefficient']*f['net_assets_usd']*r for f in funds)
        aumcoef=sum(f['aum_coefficient_usd'] for f in funds)
        outgroups[underlying]={'coverage':'ok','funds':funds,'base_quote':b,'eval_quote':n,'reset_window_return':r,'reset_window_return_bp':r*1e4,'aggregate_aum_coefficient_usd':aumcoef,'estimated_same_direction_rebalance_usd':demand,'estimated_abs_rebalance_usd':abs(demand),'direction':'buy' if demand>0 else 'sell' if demand<0 else 'flat'}
    row={'event_type':'leverage_reset_pressure_estimate','research_only':True,'live_trading_authorized':False,'eval_utc':utc(evaltime),'prior_close_utc':utc(prior_close),'holdings_captured_utc':hold.get('captured_utc'),'retrospective_holdings_capture_allowed':bool(a.allow_future_holdings_capture),'holdings_sha256':hold.get('sha256'),'formula':'sum_funds L(L-1)*net_assets*underlying_return_since_prior_close; positive means buy pressure for both long and inverse leveraged ETFs','provider_coverage':'Direxion-only mapped single-stock funds; other issuers and broad/index funds excluded, so magnitude is a lower bound for covered single-stock underlyings','underlyings':outgroups}
    payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(row,indent=2,allow_nan=False))
if __name__=='__main__':main()
