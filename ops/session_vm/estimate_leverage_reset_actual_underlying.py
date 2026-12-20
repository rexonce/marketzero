#!/usr/bin/env python3
"""Corrected leveraged-ETF close-reset pressure using actual underlying equity prices, not tokenized ETF quotes."""
import json,hashlib,datetime as dt,time
from pathlib import Path
import requests
HOLDINGS_PATHS=[Path('/home/ubuntu/repos/marketzero/artifacts/direxion_daily_holdings_snapshots.jsonl'),Path('/home/ubuntu/repos/marketzero/artifacts/leveraged_etf_official_holdings_snapshots.jsonl')]
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/leverage_reset_pressure_actual_underlying.jsonl')
MAP={'MUU':'MU','MUD':'MU','AMUU':'AMD','AMDD':'AMD','MRVU':'MRVL','GGLL':'GOOGL','GGLS':'GOOGL','TSLL':'TSLA','TSLS':'TSLA','NVDU':'NVDA','NVDD':'NVDA','MSFU':'MSFT','MSFD':'MSFT','AVL':'AVGO'}
def parse(s):return dt.datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(dt.timezone.utc)
def yahoo_minutes(symbol):
    url=f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}'
    r=requests.get(url,params={'range':'5d','interval':'1m','includePrePost':'false'},headers={'User-Agent':'Mozilla/5.0'},timeout=15)
    r.raise_for_status();j=r.json()['chart']['result'][0]
    rows=[]
    for t,c in zip(j.get('timestamp') or [],j['indicators']['quote'][0].get('close') or []):
        if c is not None:rows.append((int(t),float(c)))
    return rows,j['meta']
def nearest_before(rows,target):
    ts=int(target.timestamp());candidates=[x for x in rows if x[0]<=ts]
    return candidates[-1] if candidates else None
def merge_holdings(rows,evaltime=None,max_symbol_age_hours=96):
    rows=sorted(rows,key=lambda x:x[0])
    symbols={};provenance={};stale={}
    max_age=dt.timedelta(hours=max_symbol_age_hours)
    for t,r in rows:
        for symbol,item in (r.get('symbols') or {}).items():
            if not isinstance(item,dict) or item.get('error'):
                continue
            if evaltime is not None and t<=evaltime and evaltime-t>max_age:
                stale[symbol]={'captured_utc':r.get('captured_utc'),'age_hours':(evaltime-t).total_seconds()/3600}
                continue
            symbols[symbol]=item
            provenance[symbol]={'captured_utc':r.get('captured_utc'),'csv_sha256':item.get('csv_sha256'),'snapshot_sha256':r.get('sha256'),'age_hours_at_eval':(evaltime-t).total_seconds()/3600 if evaltime is not None and t<=evaltime else None}
    if not rows:
        raise ValueError('no holdings snapshots')
    newest=rows[-1][1]
    merged={
        'captured_utc':newest.get('captured_utc'),
        'sha256':hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest(),
        'symbols':symbols,
        'merged_snapshot_count':len(rows),
        'symbol_provenance':provenance,
        'stale_symbol_exclusions':stale,
        'max_symbol_age_hours':max_symbol_age_hours,
    }
    return merged

def latest_holdings(evaltime):
    rows=[];allrows=[]
    conservative_legacy_latency=dt.timedelta(seconds=120)
    for path in HOLDINGS_PATHS:
        if not path.exists():continue
        for line in path.open(errors='ignore'):
            try:r=json.loads(line);t=parse(r['captured_utc'])
            except:continue
            exact_completion=r.get('capture_timestamp_semantics')=='batch_completed_after_all_fetches'
            effective_t=t if exact_completion else t+conservative_legacy_latency
            allrows.append((t,r))
            if effective_t<=evaltime:rows.append((t,r))
    # no pre-close capture exists for the first day, so use latest as a documented same-day holdings approximation
    if not rows:
        return merge_holdings(allrows,evaltime),True
    return merge_holdings(rows,evaltime),False
def evaluate(eval_s):
    evaltime=parse(eval_s);hold,future=latest_holdings(evaltime)
    prior_close=(evaltime-dt.timedelta(days=1)).replace(hour=21,minute=0,second=0,microsecond=0)
    # if evaluating after today's close or exactly close, prior close is still yesterday 21:00 UTC
    groups={}
    for fund,und in MAP.items():
        x=(hold.get('symbols') or {}).get(fund) or {}
        if 'net_assets_usd' not in x or not x.get('signed_total_exposure_ratio'):continue
        L=float(x['signed_total_exposure_ratio']);coef=L*(L-1);net=float(x['net_assets_usd'])
        groups.setdefault(und,[]).append({'fund':fund,'net_assets_usd':net,'leverage':L,'rebalance_coefficient':coef,'aum_coefficient_usd':coef*net})
    out={}
    for und,funds in sorted(groups.items()):
        try:rows,meta=yahoo_minutes(und)
        except Exception as e:
            out[und]={'coverage':'yahoo_error','error':str(e),'funds':funds};continue
        b=nearest_before(rows,prior_close);n=nearest_before(rows,evaltime)
        if not b or not n:
            out[und]={'coverage':'missing_underlying_quote','funds':funds};continue
        r=n[1]/b[1]-1;demand=sum(f['rebalance_coefficient']*f['net_assets_usd']*r for f in funds)
        out[und]={'coverage':'ok','funds':funds,'base_quote':{'time_utc':dt.datetime.fromtimestamp(b[0],dt.timezone.utc).isoformat().replace('+00:00','Z'),'close':b[1]},'eval_quote':{'time_utc':dt.datetime.fromtimestamp(n[0],dt.timezone.utc).isoformat().replace('+00:00','Z'),'close':n[1]},'reset_window_return_bp':r*1e4,'aggregate_aum_coefficient_usd':sum(f['aum_coefficient_usd'] for f in funds),'estimated_same_direction_rebalance_usd':demand,'estimated_abs_rebalance_usd':abs(demand),'direction':'buy' if demand>0 else 'sell' if demand<0 else 'flat','yahoo_regular_market_price':meta.get('regularMarketPrice')}
        time.sleep(.1)
    row={'event_type':'leverage_reset_pressure_actual_underlying','research_only':True,'live_trading_authorized':False,'eval_utc':evaltime.isoformat().replace('+00:00','Z'),'prior_close_utc':prior_close.isoformat().replace('+00:00','Z'),'holdings_captured_utc':hold.get('captured_utc'),'retrospective_or_same_day_holdings_approximation':future,'causal_signal_eligible':not future,'holdings_sha256':hold.get('sha256'),'holdings_symbol_provenance':hold.get('symbol_provenance'),'stale_holdings_symbol_exclusions':hold.get('stale_symbol_exclusions'),'formula':'sum covered Direxion funds L(L-1)*net_assets*actual underlying common-stock return since prior regular close','correction':'replaces invalid use of tokenized leveraged-ETF quotes as if they were the underlying asset','underlyings':out}
    p=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(p.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    return row
if __name__=='__main__':
    import sys
    print(json.dumps(evaluate(sys.argv[1]),indent=2,allow_nan=False))
