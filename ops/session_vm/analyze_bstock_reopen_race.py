#!/usr/bin/env python3
"""Analyze the pre-registered post-pause reopening race for bStock events. Research only."""
import json,hashlib,datetime as dt,gzip,sys
from pathlib import Path
sys.path.insert(0,'/home/ubuntu/repos/marketzero-spot-execution')
from scripts.freeze_bstock_snapshot_race_entry import normalize_levels,sweep_quantity,parse_ms

FREEZE=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_reopen_race_measurement_freeze.jsonl')
SPOTDIR=Path('/home/ubuntu/repos/marketzero/artifacts/binance_spot_race_stream')
FUTDIR=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_reopen_race_measurements.jsonl')

def open_text(p):return gzip.open(p,'rt',errors='ignore') if str(p).endswith('.gz') else open(p,errors='ignore')
def scan_file(p,needles):
    out=[]
    if not p.exists():return out
    with open_text(p) as f:
        for line in f:
            if not any(n in line for n in needles):continue
            try:r=json.loads(line)
            except:continue
            out.append(r)
    return out
def recv(r):
    if r.get('recv_ms') is not None:return int(float(r['recv_ms']))
    if r.get('recv_unix') is not None:return int(float(r['recv_unix'])*1000)
    d=r.get('data') or {}
    for k in ('E','T'):
        if d.get(k) is not None:return int(d[k])
    return 0
def hour_paths(directory,prefix,day,hours):
    return [x for h in hours for x in [directory/f'{prefix}_{day}_{h:02d}.jsonl',directory/f'{prefix}_{day}_{h:02d}.jsonl.gz'] if x.exists()]
def mid_spot(r):
    d=r.get('data') or {}
    try:
        if r.get('type')=='spot_ws_book_ticker':return (float(d['b'])+float(d['a']))/2,float(d['b']),float(d['a'])
        if r.get('type')=='spot_ws_partial_depth':return (float(d['bids'][0][0])+float(d['asks'][0][0]))/2,float(d['bids'][0][0]),float(d['asks'][0][0])
    except:pass
    return None
def mid_future(r):
    d=r.get('data') or {}
    try:return (float(d['b'][0][0])+float(d['a'][0][0]))/2,float(d['b'][0][0]),float(d['a'][0][0])
    except:return None
def nearest(rows,target,kind,tol=1800,before=False):
    best=None;bd=None;bm=None
    for r in rows:
        t=recv(r)
        if before and t>target:continue
        dist=abs(t-target)
        if dist<=tol and (bd is None or dist<bd):
            m=mid_spot(r) if kind=='spot' else mid_future(r)
            if m:best,bd,bm=r,dist,m
    return (best,bd,bm) if best else None
def first_after(rows,target,kind,tol=3000):
    vals=[]
    for r in rows:
        t=recv(r)
        if t>=target:
            m=mid_spot(r) if kind=='spot' else mid_future(r)
            if m:vals.append((t,r,m))
    return min(vals,key=lambda x:x[0]) if vals else None
def depth_metrics(row):
    d=(row.get('data') or {}) if row else {}
    bids=normalize_levels(d.get('bids'));asks=normalize_levels(d.get('asks'))
    bnot=sum(p*q for p,q in bids);anot=sum(p*q for p,q in asks)
    return {'bid_notional_top5_usd':bnot,'ask_notional_top5_usd':anot,'depth_imbalance':(bnot-anot)/(bnot+anot) if bnot+anot else None}
def fut_depth_metrics(row):
    d=(row.get('data') or {}) if row else {}
    bids=normalize_levels(d.get('b'));asks=normalize_levels(d.get('a'))
    bnot=sum(p*q for p,q in bids);anot=sum(p*q for p,q in asks)
    return bids,asks,{'bid_notional_visible_usd':bnot,'ask_notional_visible_usd':anot,'depth_imbalance':(bnot-anot)/(bnot+anot) if bnot+anot else None}

def main():
    freeze=[json.loads(x) for x in FREEZE.read_text().splitlines() if x.strip()][-1]
    pre=parse_ms(freeze['preclose_reference_utc']);reopen=parse_ms(freeze['reopen_utc'])
    day=dt.datetime.fromtimestamp(reopen/1000,dt.timezone.utc).strftime('%Y%m%d')
    spot_paths=hour_paths(SPOTDIR,'binance_spot_race_stream',day,[0,1])
    fut_paths=hour_paths(FUTDIR,'binance_execution_stream',day,[0,1])
    symbols=[x['symbol'] for x in freeze['symbols']]
    spot=[]
    needles=[needle for s in symbols for needle in (f'"symbol":"{s}"', f'"symbol": "{s}"')]
    for p in spot_paths:spot.extend(scan_file(p,needles))
    fut=[]
    futneedles=[needle for s in symbols for needle in (f'"symbol":"{s}USDT"', f'"symbol": "{s}USDT"')]
    for p in fut_paths:fut.extend(scan_file(p,futneedles))
    results=[]
    for spec in freeze['symbols']:
        s=spec['symbol'];fsym=s+'USDT'
        sr=[r for r in spot if r.get('symbol')==s]
        fr=[r for r in fut if r.get('symbol')==fsym and r.get('event')=='depthUpdate']
        quote_rows=[r for r in sr if r.get('type') in ('spot_ws_book_ticker','spot_ws_partial_depth')]
        depth_rows=[r for r in sr if r.get('type')=='spot_ws_partial_depth']
        trade_rows=[r for r in sr if r.get('type')=='spot_ws_agg_trade']
        pre_s=nearest(quote_rows,pre,'spot',tol=5000,before=True);pre_f=nearest(fr,pre,'future',tol=5000,before=True)
        reopen_s=first_after(quote_rows,reopen,'spot');reopen_f=first_after(fr,reopen,'future')
        trades_after=sorted([recv(r) for r in trade_rows if recv(r)>=reopen])
        item={'symbol':s,'role':spec['role'],'preclose':None,'reopen':None,'first_postreopen_trade_delay_ms':(trades_after[0]-reopen if trades_after else None),'arms':[]}
        if pre_s and pre_f:
            item['preclose']={'spot_mid':pre_s[2][0],'perp_mid':pre_f[2][0],'spot_basis_bp':(pre_s[2][0]/pre_f[2][0]-1)*1e4,'spot_quote_distance_ms':pre-recv(pre_s[0]),'perp_quote_distance_ms':pre-recv(pre_f[0])}
        if reopen_s and reopen_f:
            item['reopen']={'spot_mid':reopen_s[2][0],'perp_mid':reopen_f[2][0],'spot_basis_bp':(reopen_s[2][0]/reopen_f[2][0]-1)*1e4,'spot_delay_ms':reopen_s[0]-reopen,'perp_delay_ms':reopen_f[0]-reopen}
            if item['preclose']:
                item['reopen']['spot_mid_change_from_preclose_bp']=(reopen_s[2][0]/pre_s[2][0]-1)*1e4
                item['reopen']['perp_mid_change_from_preclose_bp']=(reopen_f[2][0]/pre_f[2][0]-1)*1e4
        if pre_s:
            qty=1000.0/pre_s[2][0]
        else:qty=None
        for off in freeze['measurement_offsets_after_reopen_secs']:
            target=reopen+off*1000
            ds=nearest(depth_rows,target,'spot',tol=1800)
            df=nearest(fr,target,'future',tol=1800)
            arm={'offset_secs':off}
            if not ds or not df or qty is None:
                arm['status']='missing_contemporaneous_depth'
            else:
                sd=(ds[0].get('data') or {});sbids=normalize_levels(sd.get('bids'));sasks=normalize_levels(sd.get('asks'))
                fd=(df[0].get('data') or {});fbids=normalize_levels(fd.get('b'));fasks=normalize_levels(fd.get('a'))
                spot_exit=sweep_quantity(sbids,qty,'sell_spot');perp_exit=sweep_quantity(fasks,qty,'buyback_perp')
                smid=ds[2][0];fmid=df[2][0]
                arm.update({'status':'measured','spot_mid':smid,'perp_mid':fmid,'spot_basis_bp':(smid/fmid-1)*1e4,'spot_mid_change_from_preclose_bp':(smid/pre_s[2][0]-1)*1e4 if pre_s else None,'perp_mid_change_from_preclose_bp':(fmid/pre_f[2][0]-1)*1e4 if pre_f else None,'spot_depth':depth_metrics(ds[0]),'perp_depth':fut_depth_metrics(df[0])[2],'fixed_1000usd_spot_exit_complete':spot_exit['complete'],'fixed_1000usd_perp_buyback_complete':perp_exit['complete'],'fixed_1000usd_spot_exit_vwap':spot_exit['vwap'],'fixed_1000usd_perp_buyback_vwap':perp_exit['vwap']})
                if spot_exit['complete'] and perp_exit['complete'] and pre_s and pre_f:
                    # mid-reference race control, not a trade decision: compare visible exit value with preclose mid acquisition cost on both legs.
                    entry_spot=1000.0;entry_perp=qty*pre_f[2][0]
                    gross=(spot_exit['filled_notional_usd']-entry_spot)+(entry_perp-perp_exit['filled_notional_usd'])
                    arm['fixed_1000usd_race_execution_return_bp_before_credit']=gross/1000.0*1e4
            item['arms'].append(arm)
        results.append(item)
    row={'event_type':'bstock_reopen_race_measurement','research_only':True,'live_trading_authorized':False,'evaluated_utc':dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z'),'freeze_sha256':freeze['sha256'],'results':results}
    payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(row,indent=2,allow_nan=False))
if __name__=='__main__':main()
