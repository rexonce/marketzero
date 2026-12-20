#!/usr/bin/env python3
"""Capture official Direxion daily holdings CSVs for leveraged-ETF rebalance research. Research only."""
import csv,hashlib,io,json,datetime as dt,sys
from pathlib import Path
import requests
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/direxion_daily_holdings_snapshots.jsonl')
SYMS=sys.argv[1:] or ['MUU','MUD','SOXL','SOXS','TMF','TMV','KORU','TSLL','TSLS','NVDU','NVDD','AVL','AMUU','AMDD','MSFU','MSFD','GGLL','GGLS','MRVU']

def parse_symbol(sym,text):
    lines=text.splitlines();shares=None;header=None
    for i,line in enumerate(lines):
        if line.startswith('Shares Outstanding:'):
            try:shares=float(line.split(':',1)[1].strip())
            except:pass
        if line.startswith('"TradeDate"'):
            header=i;break
    if header is None:raise ValueError('missing TradeDate header')
    rows=list(csv.DictReader(io.StringIO('\n'.join(lines[header:]))))
    def val(r):
        try:return float(r.get('MarketValue') or 0)
        except:return 0.0
    def pct(r):
        try:return float(r.get('HoldingsPercent') or 0)
        except:return 0.0
    nonswap=[r for r in rows if 'SWAP ASSET LEG' not in (r.get('SecurityDescription') or '')]
    swap=[r for r in rows if 'SWAP ASSET LEG' in (r.get('SecurityDescription') or '')]
    equity=[r for r in nonswap if (r.get('StockTicker') or '').strip()]
    ratio_rows=[r for r in rows if abs(pct(r))>1e-9]
    net=(sum(pct(r)*val(r) for r in ratio_rows)/sum(pct(r)**2 for r in ratio_rows)*100.0) if ratio_rows else 0.0
    implied=[val(r)/(pct(r)/100.0) for r in ratio_rows]
    signed_swap=sum(val(r) for r in swap);gross_swap=sum(abs(val(r)) for r in swap)
    direct_eq=sum(val(r) for r in equity)
    trade_dates=sorted({r.get('TradeDate') for r in rows if r.get('TradeDate')})
    return {'symbol':sym,'parser_version':'holdings_percent_net_assets_v2','shares_outstanding':shares,'trade_dates':trade_dates,'net_assets_usd':net,'implied_net_assets_min_usd':min(implied) if implied else None,'implied_net_assets_max_usd':max(implied) if implied else None,'holdings_assets_sum_not_net_usd':sum(val(r) for r in nonswap),'direct_equity_usd':direct_eq,'signed_swap_notional_usd':signed_swap,'gross_swap_notional_usd':gross_swap,'signed_total_exposure_usd':direct_eq+signed_swap,'signed_total_exposure_ratio':(direct_eq+signed_swap)/net if net else None,'gross_swap_ratio':gross_swap/net if net else None,'direct_equity_ratio':direct_eq/net if net else None,'nav_per_share_est':net/shares if net and shares else None,'top_nonswap_positions':[{'description':r.get('SecurityDescription'),'ticker':r.get('StockTicker'),'market_value_usd':val(r),'pct_nav':pct(r)} for r in sorted(nonswap,key=val,reverse=True)[:8]],'row_count':len(rows)}

def main():
    started=dt.datetime.now(dt.timezone.utc);row={'event_type':'direxion_daily_holdings_snapshot','research_only':True,'live_trading_authorized':False,'capture_started_utc':started.isoformat().replace('+00:00','Z'),'source':'https://www.direxion.com/holdings/{symbol}.csv','symbols':{}}
    for sym in SYMS:
        url=f'https://www.direxion.com/holdings/{sym}.csv'
        try:
            res=requests.get(url,headers={'User-Agent':'Mozilla/5.0 research'},timeout=15)
            if res.status_code!=200 or 'TradeDate' not in res.text:
                row['symbols'][sym]={'error':f'http_{res.status_code}','url':url};continue
            item=parse_symbol(sym,res.text);item['csv_sha256']=hashlib.sha256(res.content).hexdigest();item['url']=url
            row['symbols'][sym]=item
        except Exception as e:row['symbols'][sym]={'error':type(e).__name__+': '+str(e)[:200],'url':url}
    completed=dt.datetime.now(dt.timezone.utc)
    row['captured_utc']=completed.isoformat().replace('+00:00','Z')
    row['capture_timestamp_semantics']='batch_completed_after_all_fetches'
    payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'captured_utc':row['captured_utc'],'symbols':len(row['symbols']),'errors':sum(1 for x in row['symbols'].values() if 'error' in x),'sha256':row['sha256']}))
if __name__=='__main__':main()
