#!/usr/bin/env python3
import json,glob,os,bisect,statistics,datetime
from pathlib import Path
A='/home/ubuntu/repos/marketzero/artifacts'

def last_json(path, pred=lambda r: True):
    out=None
    if not os.path.exists(path):return None
    for l in open(path):
        try:r=json.loads(l)
        except:continue
        if pred(r):out=r
    return out

def latest_perp_depth(hours_back=4):
    now=datetime.datetime.now(datetime.timezone.utc)
    rows=[]
    for i in range(hours_back+1):
        d=now-datetime.timedelta(hours=i)
        for gz in [False,True]:
            p=f'{A}/binance_execution_depth_stream/binance_execution_stream_{d:%Y%m%d_%H}.jsonl'+('.gz' if gz else '')
            if not os.path.exists(p):continue
            fh=__import__('gzip').open(p,'rt') if gz else open(p)
            for l in fh:
                try:r=json.loads(l)
                except:continue
                if r.get('symbol')=='MUUUSDT' and r.get('event')=='depthUpdate':
                    q=r['data']; rows.append((r['recv_unix'],float(q['b'][0][0]),float(q['a'][0][0])))
            fh.close()
    return max(rows) if rows else None

def latest_spot_book(hours_back=4):
    now=datetime.datetime.now(datetime.timezone.utc);rows=[]
    for i in range(hours_back+1):
        d=now-datetime.timedelta(hours=i)
        for gz in [False,True]:
            p=f'{A}/binance_spot_execution_stream/binance_spot_execution_stream_{d:%Y%m%d_%H}.jsonl'+('.gz' if gz else '')
            if not os.path.exists(p):continue
            fh=__import__('gzip').open(p,'rt') if gz else open(p)
            for l in fh:
                try:r=json.loads(l)
                except:continue
                x=(r.get('symbols') or {}).get('MUU')
                if x:rows.append((r['recv_ms']/1000,float(x['bid']),float(x['ask'])))
            fh.close()
    return max(rows) if rows else None

def summarize_transfers():
    ops={'0x5948602680fe4aea08d98302337a2715b3aadad1','0x52854a35cf896a57b3a861ba7fbd2171f2445ef2','0xc94e485510c458860f89d23dcb8dd34bd10e6b8b','0xa42436335a41fa6c82cde224ae2b82c025027e5b','0x45e35fe982f3869221b222abea372fa97aa7679d','0x0000000000000000000000000000000000000000'}
    out=[]
    for l in open(f'{A}/bstock_transfer_events.jsonl'):
        try:r=json.loads(l)
        except:continue
        if r.get('event_type')!='bstock_transfer':continue
        if (r.get('from_address') or r.get('from')) in ops and (r.get('to_address') or r.get('to')) not in ops:
            out.append(r)
    return out[-10:],sum(float(r.get('amount_raw_units') or 0) for r in out)

mult=last_json(f'{A}/bstock_multiplier_priority_snapshots.jsonl',lambda r: (r.get('symbols') or {}).get('MUU') is not None)
supply=last_json(f'{A}/bstock_supply_breakdown.jsonl',lambda r:r.get('symbol')=='MUU')
external=last_json(f'{A}/external_bstock_venue_snapshots.jsonl',lambda r:(r.get('venues') or {}).get('MUUB') is not None)
rwa=last_json(f'{A}/bstock_rwa_event_priority_snapshots.jsonl',lambda r:(r.get('dynamic') or {}).get('MUU') is not None)
holders=last_json(f'{A}/muu_holder_snapshots.jsonl',lambda r:r.get('holders') is not None)
exact_events=[]
for p in [f'{A}/bstock_multiplier_exact_events.jsonl',f'{A}/muu_exact_multiplier_events.jsonl']:
    if os.path.exists(p):
        for l in open(p):
            try:r=json.loads(l)
            except:continue
            if str(r.get('symbol') or '').upper()=='MUU':exact_events.append(r)
m=(mult or {}).get('symbols',{}).get('MUU',{})
m0=1.0039519680686277
inc=None if not m else (float(m.get('new_ui_multiplier') or 0)/m0-1 if m.get('new_ui_multiplier') else None)
sp=latest_spot_book();pp=latest_perp_depth()
entry_spot=14.014438;entry_perp=14.015031;ui=713.549822;perpq=713.519643
mark={}
if sp and pp:
    smid=(sp[1]+sp[2])/2;pmid=(pp[1]+pp[2])/2
    mark={'spot_mid':smid,'perp_mid':pmid,'spot_premium_bp_vs_perp':(smid/pmid-1)*1e4,'perp_premium_bp_vs_spot':(pmid/smid-1)*1e4,'control_pnl_usd':ui*(smid-entry_spot)+perpq*(entry_perp-pmid)}
    if inc is not None:
        extra_ui=ui*inc
        mark['extra_ui_units']=extra_ui;mark['credit_usd_at_spot_mid']=extra_ui*smid;mark['treatment_pnl_usd']=mark['control_pnl_usd']+mark['credit_usd_at_spot_mid']
rwa_muu=(rwa or {}).get('dynamic',{}).get('MUU',{})
print(json.dumps({'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'multiplier':m,'increment_bp':None if inc is None else inc*1e4,'pending_multiplier':m.get('pending_multiplier'),'pending_effective_utc':m.get('pending_effective_at_utc'),'exact_multiplier_events':exact_events[-5:],'rwa_public':rwa_muu,'rwa_reference_ratio':None if not rwa_muu or not rwa_muu.get('reference_price') else rwa_muu.get('token_price')/rwa_muu.get('reference_price'),'holder_snapshot':holders,'supply':supply,'external':external,'spot':sp,'perp':pp,'paper_mark':mark,'operational_outflows':summarize_transfers()},indent=2,sort_keys=True))
