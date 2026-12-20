#!/usr/bin/env python3
"""Append causal pre-activation MUU multiplier forecasts. Research only."""
import json,hashlib,datetime as dt
from pathlib import Path
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/muu_dynamic_multiplier_forecasts.jsonl')
RWA=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_rwa_public_snapshots.jsonl')
SUPPLY=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_supply_breakdown.jsonl')
RECORD=138440.47121687;DIVIDEND=0.49981

def rows(p):
 if not p.exists():return []
 out=[]
 for line in p.open(errors='ignore'):
  try:out.append(json.loads(line))
  except:pass
 return out

def latest_rwa():
 for r in reversed(rows(RWA)):
  d=(r.get('dynamic') or {}).get('MUU')
  if d:return r,d
 return {},{}

def latest_perp_market():
 now=dt.datetime.now(dt.timezone.utc);day=now.strftime('%Y%m%d');hour=now.hour;now_ms=int(now.timestamp()*1000)
 path=Path(f'/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream/binance_execution_stream_{day}_{hour:02d}.jsonl')
 best=None
 if path.exists():
  for line in path.open(errors='ignore'):
   try:r=json.loads(line)
   except:continue
   if r.get('symbol')!='MUUUSDT':continue
   d=r.get('data') or {}
   try:bid=float(d['b']);ask=float(d['a'])
   except:continue
   t=int(float(d.get('E') or d.get('T') or (float(r.get('recv_unix',0))*1000)))
   if now_ms-t<120000:best={'mid':(bid+ask)/2,'bid':bid,'ask':ask,'utc':dt.datetime.fromtimestamp(t/1000,dt.timezone.utc).isoformat().replace('+00:00','Z')}
 return best

def latest_supply():
 xs=[r for r in rows(SUPPLY) if r.get('symbol')=='MUU']
 return xs[-1] if xs else {}

def main():
 rwa,dyn=latest_rwa();supply=latest_supply();perp=latest_perp_market()
 rwa_ref=dyn.get('reference_price')
 ref=(perp or {}).get('mid') or rwa_ref
 token=dyn.get('token_price')
 mult=dyn.get('shares_multiplier')
 supply_raw=supply.get('total_supply_raw_units')
 ratio=RECORD/supply_raw if supply_raw else None
 row={
  'event_type':'muu_dynamic_multiplier_forecast','research_only':True,'live_trading_authorized':False,
  'frozen_utc':dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z'),
  'activation_utc':'2026-12-17T01:00:00Z','dividend_per_underlying':DIVIDEND,
  'rwa_snapshot_utc':rwa.get('captured_utc'),'rwa_reference_price':rwa_ref,'perp_market':perp,'reference_price':ref,'token_price_scaled':token,'current_ui_multiplier':mult,
  'conversion_price_proxy':ref,'conversion_price_proxy_source':'perp_mid_if_fresh_else_rwa_reference',
  'supply_snapshot_utc':supply.get('captured_utc'),'total_supply_raw_units':supply_raw,'record_raw_supply':RECORD,'supply_ratio_record_to_current':ratio,
  'predicted_increment_bp':{},
  'formula':'increment_bp = withholding_factor * dividend / conversion_price_proxy * 10000; dilution variant multiplies by record/current raw supply ratio',
 }
 if ref:
  gross=DIVIDEND/float(ref)*10000;net=0.7*gross
  row['predicted_increment_bp']={
   'gross_no_dilution':gross,'withheld30_no_dilution':net,
   'gross_global_dilution_at_current_supply':gross*ratio if ratio else None,
   'withheld30_global_dilution_at_current_supply':net*ratio if ratio else None,
  }
 payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)
 row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps({'frozen_utc':row['frozen_utc'],'reference_price':ref,'supply':supply_raw,'predicted':row['predicted_increment_bp'],'sha256':row['sha256']},indent=2))
if __name__=='__main__':main()
