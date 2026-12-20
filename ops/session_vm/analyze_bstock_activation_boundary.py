#!/usr/bin/env python3
"""Causal measurement of bStock trading around the 2026-12-17T01:00Z activation boundary. Research only."""
import json,gzip,hashlib,datetime as dt
from pathlib import Path
A=Path('/home/ubuntu/repos/marketzero/artifacts')
def tape_paths(directory,prefix,day,hours):
    out=[]
    for hour in hours:
        plain=directory/f'{prefix}_{day}_{hour:02d}.jsonl'
        compressed=directory/f'{prefix}_{day}_{hour:02d}.jsonl.gz'
        if plain.exists():out.append(plain)
        elif compressed.exists():out.append(compressed)
    return out
SPOT=tape_paths(A/'binance_spot_race_stream','binance_spot_race_stream','20261217',[0,1])
FUT=tape_paths(A/'binance_execution_depth_stream','binance_execution_stream','20261217',[0,1])
OUT=A/'bstock_activation_boundary_measurements.jsonl'
TARGET=1797469200000
SYMS=['CRM','MUU','SPY']
OFFSETS=[0.1,0.5,1,2,5,10,20,30,60,120,300]

def recv(r):
    if r.get('recv_ms') is not None:return int(r['recv_ms'])
    if r.get('recv_unix') is not None:return int(float(r['recv_unix'])*1000)
    d=r.get('data') or {}
    return int(d.get('E') or d.get('T') or 0)
def midspot(r):
    d=r.get('data') or {}
    try:return (float(d['bids'][0][0])+float(d['asks'][0][0]))/2
    except:return None
def midfut(r):
    d=r.get('data') or {}
    try:return (float(d['b'][0][0])+float(d['a'][0][0]))/2
    except:return None
def nearest(rows,t,before=False,tol=10000):
    best=None;bd=None
    for r in rows:
        x=recv(r)
        if before and x>=t:continue
        d=abs(x-t)
        if d<=tol and (bd is None or d<bd):best=(x,r);bd=d
    return best
def scan():
    spot={s:[] for s in SYMS};trades={s:[] for s in SYMS};fut={s:[] for s in SYMS}
    needles={s:[('"symbol":"'+s+'"').encode(),('"symbol": "'+s+'"').encode()] for s in SYMS}
    for p in SPOT:
      if not p.exists():continue
      opener=gzip.open if str(p).endswith('.gz') else open
      with opener(p,'rb') as fh:
       for b in fh:
        for s,ns in needles.items():
          if any(n in b for n in ns):
            try:r=json.loads(b)
            except:break
            if r.get('symbol')!=s:break
            if r.get('type')=='spot_ws_partial_depth':spot[s].append(r)
            elif r.get('type')=='spot_ws_agg_trade':trades[s].append(r)
            break
    fneedles={s:[('"symbol":"'+s+'USDT"').encode(),('"symbol": "'+s+'USDT"').encode()] for s in SYMS}
    for p in FUT:
      if not p.exists():continue
      opener=gzip.open if str(p).endswith('.gz') else open
      with opener(p,'rb') as fh:
       for b in fh:
        for s,ns in fneedles.items():
          if any(n in b for n in ns):
            try:r=json.loads(b)
            except:break
            if r.get('symbol')==s+'USDT' and r.get('event')=='depthUpdate':fut[s].append(r)
            break
    return spot,trades,fut
spot,trades,fut=scan()
res=[]
for s in SYMS:
    pre_s=nearest(spot[s],TARGET,before=True);pre_f=nearest(fut[s],TARGET,before=True)
    item={'symbol':s,'target_utc':'2026-12-17T01:00:00Z','pre':None,'offsets':[],'trade_windows':{}}
    if pre_s and pre_f:
      sm=midspot(pre_s[1]);fm=midfut(pre_f[1])
      item['pre']={'spot_ms':pre_s[0],'perp_ms':pre_f[0],'spot_mid':sm,'perp_mid':fm,'basis_bp':(sm/fm-1)*1e4,'spot_age_ms':TARGET-pre_s[0],'perp_age_ms':TARGET-pre_f[0]}
    for off in OFFSETS:
      t=TARGET+int(off*1000);ns=nearest(spot[s],t,tol=1800);nf=nearest(fut[s],t,tol=1800)
      row={'offset_secs':off}
      if ns and nf:
        sm=midspot(ns[1]);fm=midfut(nf[1])
        row.update({'spot_ms':ns[0],'perp_ms':nf[0],'spot_mid':sm,'perp_mid':fm,'basis_bp':(sm/fm-1)*1e4})
        if item['pre']:
          row['spot_change_bp']=(sm/item['pre']['spot_mid']-1)*1e4
          row['perp_change_bp']=(fm/item['pre']['perp_mid']-1)*1e4
          row['excess_spot_vs_perp_bp']=row['spot_change_bp']-row['perp_change_bp']
      else:row['status']='missing_contemporaneous_depth'
      item['offsets'].append(row)
    for start,end in [(0,0.5),(0.5,1),(1,2),(2,5),(5,20),(20,60),(60,300)]:
      a=TARGET+int(start*1000);z=TARGET+int(end*1000)
      rows=[r for r in trades[s] if a<=recv(r)<z]
      sell=[];buy=[]
      for r in rows:
        d=r.get('data') or {};x=(float(d['p']),float(d['q']))
        (sell if d.get('m') else buy).append(x)
      def agg(v):
        q=sum(x[1] for x in v);return {'rows':len(v),'qty':q,'vwap':sum(p*q for p,q in v)/q if q else None}
      item['trade_windows'][f'{start:g}_{end:g}s']={'sell_taker':agg(sell),'buy_taker':agg(buy)}
    res.append(item)
row={'event_type':'bstock_activation_boundary_measurement','research_only':True,'live_trading_authorized':False,'evaluated_utc':dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z'),'results':res}
p=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(p.encode()).hexdigest()
with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps(row,indent=2,allow_nan=False))
