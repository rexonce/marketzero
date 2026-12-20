#!/usr/bin/env python3
"""Capture official ProShares daily holdings CSVs for leveraged-ETF reset/income research. Research only."""
import csv,hashlib,io,json,datetime as dt,sys
from pathlib import Path
import requests
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/proshares_daily_holdings_snapshots.jsonl')
TARGETS={'TQQQ':3.0,'SQQQ':-3.0,'UVXY':1.5}
SYMS=sys.argv[1:] or list(TARGETS)
def num(x):
    try:return float(str(x).replace(',','').strip())
    except:return 0.0
def parse(sym,text):
    lines=text.splitlines();asof=None;hi=None
    for i,line in enumerate(lines):
        if line.startswith('AS OF '):asof=line.split(',',1)[0].replace('AS OF ','').strip()
        if line.startswith('Fund Ticker'):hi=i;break
    if hi is None:raise ValueError('missing header')
    raw=list(csv.DictReader(io.StringIO('\n'.join(lines[hi:]))))
    rows=[]
    for rw in raw:
        rr={(k.strip() if k else k):(v.strip() if isinstance(v,str) else v) for k,v in rw.items() if k is not None}
        if rr.get('Fund Ticker'):rows.append(rr)
    def expo(r):return num(r.get('Exposure Value (Notional + G/L)'))
    def mv(r):return num(r.get('Market Value'))
    def cashlike_row(r):
        desc=(r.get('Security Description') or '').upper()
        if any(x in desc for x in ('SWAP','FUTURE','FUTR','FUT','E-MINI')):
            return False
        return any(x in desc for x in ('MNY MKT','MONEY MARKET','TREASURY','REPURCHASE','CASH','NET OTHER ASSETS'))
    def direct_equity_row(r):
        return bool((r.get('Security Ticker') or '').strip()) and not cashlike_row(r)
    def derivative_row(r):
        desc=(r.get('Security Description') or '').upper()
        return any(x in desc for x in ('SWAP','FUTURE','FUTR','FUT','E-MINI'))
    def economic_exposure(r):
        if cashlike_row(r):
            return 0.0
        derivative=expo(r)
        if derivative:
            return derivative
        return mv(r) if direct_equity_row(r) else 0.0
    signed=sum(economic_exposure(r) for r in rows);gross=sum(abs(economic_exposure(r)) for r in rows);assets=sum(mv(r) for r in rows)
    target=TARGETS.get(sym);net=signed/target if target else None
    swaps=[r for r in rows if 'SWAP' in (r.get('Security Description') or '').upper()]
    futures=[r for r in rows if any(x in (r.get('Security Description') or '').upper() for x in ('FUTURE','FUTR','FUT','E-MINI'))]
    direct=[r for r in rows if direct_equity_row(r)]
    cashlike=[r for r in rows if mv(r) and r not in direct]
    def brief(r):return {'description':r.get('Security Description'),'ticker':r.get('Security Ticker'),'exposure_usd':expo(r),'economic_exposure_usd':economic_exposure(r),'market_value_usd':mv(r)}
    return {'symbol':sym,'as_of':asof,'target_leverage':target,'net_assets_inferred_usd':net,'signed_exposure_usd':signed,'gross_exposure_usd':gross,'signed_exposure_ratio':signed/net if net else None,'gross_exposure_ratio':gross/net if net else None,'market_value_assets_sum_usd':assets,'assets_to_inferred_nav_ratio':assets/net if net else None,'signed_swap_exposure_usd':sum(expo(r) for r in swaps),'gross_swap_exposure_usd':sum(abs(expo(r)) for r in swaps),'signed_futures_exposure_usd':sum(expo(r) for r in futures),'direct_equity_market_value_usd':sum(mv(r) for r in direct),'cashlike_market_value_usd':sum(mv(r) for r in cashlike),'top_rows':[brief(r) for r in sorted(rows,key=lambda x:abs(economic_exposure(x)) or mv(x),reverse=True)[:10]],'row_count':len(rows)}
def main():
    now=dt.datetime.now(dt.timezone.utc);out={'event_type':'proshares_daily_holdings_snapshot','research_only':True,'live_trading_authorized':False,'captured_utc':now.isoformat().replace('+00:00','Z'),'source':'https://accounts.profunds.com/etfdata/ByFund/{symbol}-psdlyhld.csv','symbols':{}}
    for sym in SYMS:
        url=f'https://accounts.profunds.com/etfdata/ByFund/{sym}-psdlyhld.csv'
        try:
            res=requests.get(url,headers={'User-Agent':'Mozilla/5.0 research'},timeout=15)
            if res.status_code!=200 or 'Fund Ticker' not in res.text:out['symbols'][sym]={'error':f'http_{res.status_code}','url':url};continue
            x=parse(sym,res.text);x['csv_sha256']=hashlib.sha256(res.content).hexdigest();x['url']=url;out['symbols'][sym]=x
        except Exception as e:out['symbols'][sym]={'error':type(e).__name__+': '+str(e)[:200],'url':url}
    payload=json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False);out['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as f:f.write(json.dumps(out,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'captured_utc':out['captured_utc'],'symbols':len(out['symbols']),'errors':sum(1 for x in out['symbols'].values() if 'error' in x),'sha256':out['sha256']}))
if __name__=='__main__':main()
