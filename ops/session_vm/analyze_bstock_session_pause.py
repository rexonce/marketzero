#!/usr/bin/env python3
"""Analyze whether Binance spot bStock tape is executable/live across the 00:59-01:05 UTC RWA pause. Research only."""
import json,datetime as dt,hashlib
from pathlib import Path
SPOT=Path('/home/ubuntu/repos/marketzero/artifacts/binance_spot_race_stream/binance_spot_race_stream_20261217_00.jsonl')
SPOT2=Path('/home/ubuntu/repos/marketzero/artifacts/binance_spot_race_stream/binance_spot_race_stream_20261217_01.jsonl')
RWA=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_rwa_event_priority_snapshots.jsonl')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_session_pause_measurements.jsonl')
START=dt.datetime.fromisoformat('2026-12-17T00:55:00+00:00')
END=dt.datetime.fromisoformat('2026-12-17T01:08:00+00:00')

def ts(r):
 try:
  if r.get('recv_ms') is not None:return dt.datetime.fromtimestamp(float(r['recv_ms'])/1000,dt.timezone.utc)
  if r.get('ts'):return dt.datetime.fromisoformat(str(r['ts']).replace('Z','+00:00'))
  if r.get('captured_utc'):return dt.datetime.fromisoformat(str(r['captured_utc']).replace('Z','+00:00'))
 except:return None

def rows(paths):
 for p in paths:
  if not p.exists():continue
  for l in p.open(errors='ignore'):
   try:r=json.loads(l)
   except:continue
   t=ts(r)
   if t and START<=t<=END:yield r,t

def minute_key(t):return t.strftime('%H:%M')
def summarize_spot(sym):
 rr=[]
 for p in [SPOT,SPOT2]:
  rr.extend(rows([p]))
 xs=[(t,r) for r,t in rr if r.get('symbol')==sym]
 by={}
 for t,r in xs:
  k=minute_key(t);d=by.setdefault(k,{'depth_rows':0,'book_rows':0,'trade_rows':0,'update_ids':set(),'trade_qty':0.0,'first_trade':None,'last_trade':None})
  typ=r.get('type')
  if typ=='spot_ws_partial_depth':
   d['depth_rows']+=1;d['update_ids'].add((r.get('data') or {}).get('lastUpdateId'))
  elif typ=='spot_ws_book_ticker':d['book_rows']+=1
  elif typ=='spot_ws_agg_trade':
   d['trade_rows']+=1
   dat=r.get('data') or {}
   try:d['trade_qty']+=float(dat.get('q') or 0)
   except:pass
   d['first_trade']=d['first_trade'] or t.isoformat();d['last_trade']=t.isoformat()
 return {k:{kk:(len(vv) if kk=='update_ids' else vv) for kk,vv in d.items() if kk!='update_ids'}|{'distinct_depth_update_ids':len(d['update_ids'])} for k,d in sorted(by.items())}

def summarize_rwa(sym):
 out=[]
 for r,t in rows([RWA]):
  d=(r.get('dynamic') or {}).get(sym)
  if d:out.append({'utc':t.isoformat(),'open_state':d.get('open_state'),'market_status':d.get('market_status'),'reason_code':d.get('reason_code'),'next_open_ms':d.get('next_open_ms'),'next_close_ms':d.get('next_close_ms')})
 return out

def main():
 res={s:{'spot_by_minute':summarize_spot(s),'rwa_state':summarize_rwa(s)} for s in ['CRM','MUU','SPY']}
 row={'event_type':'bstock_session_pause_measurement','research_only':True,'live_trading_authorized':False,'evaluated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'window':[START.isoformat(),END.isoformat()],'results':res}
 payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps(row,indent=2,allow_nan=False))
if __name__=='__main__':main()
