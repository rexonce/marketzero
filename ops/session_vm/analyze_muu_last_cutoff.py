#!/usr/bin/env python3
"""Last pre-suspension MUU withdrawal/migration segmentation check. Research only."""
import json,hashlib,datetime as dt
from pathlib import Path
ART=Path('/home/ubuntu/repos/marketzero/artifacts')
HOT='0x52854a35cf896a57b3a861ba7fbd2171f2445ef2'
LABELED={
 HOT:'hotwallet','0x5948602680fe4aea08d98302337a2715b3aadad1':'minting','0xc94e485510c458860f89d23dcb8dd34bd10e6b8b':'redemption','0xa42436335a41fa6c82cde224ae2b82c025027e5b':'issuer_operator','0x45e35fe982f3869221b222abea372fa97aa7679d':'admin','0x5a52e96bacdabb82fd05763e25335261b270efcb':'binance_cold28','0xed9b63d1d4efa9ae415854486400c9354227bcdd':'binance_deposit_ceffu','0xe2588c219697f520757b82f5b0119d72bddc0e13':'bstock_custody_proxy','0x1d40c7717b8c43f877644ba86ec353bdc35c03dc':'binance138','0x0000000000000000000000000000000000000000':'zero'}
def lab(x):return LABELED.get(str(x).lower(),'unlabeled')
def read(name):
 p=ART/name
 if not p.exists():return []
 out=[]
 for line in p.open(errors='ignore'):
  try:out.append(json.loads(line))
  except:pass
 return out
now=dt.datetime.now(dt.timezone.utc);start=now.replace(hour=23,minute=0,second=0,microsecond=0)
start_unix=start.timestamp()
transfers=[]
for r in read('bstock_transfer_events.jsonl'):
 if r.get('event_type')!='bstock_transfer' or r.get('symbol')!='MUU':continue
 if float(r.get('block_timestamp_unix') or 0)>=start_unix:transfers.append(r)
supplies=[r for r in read('bstock_supply_breakdown.jsonl') if r.get('symbol')=='MUU']
latest_supply=supplies[-1] if supplies else{}
venues=read('external_bstock_venue_snapshots.jsonl');latest_venue=venues[-1] if venues else{}
rwa=read('bstock_rwa_event_priority_snapshots.jsonl');latest_rwa=rwa[-1] if rwa else{}
rows=[]
agg={'mint':0.0,'burn':0.0,'hotwallet_to_unlabeled':0.0,'unlabeled_to_hotwallet':0.0,'labeled_to_unlabeled':0.0,'unlabeled_to_labeled':0.0,'unlabeled_to_unlabeled':0.0}
for r in transfers:
 amt=float(r.get('amount_raw_units') or 0);typ=r.get('transfer_type');fl=lab(r.get('from'));tl=lab(r.get('to'))
 if typ in ('mint','burn'):agg[typ]+=amt
 if typ=='transfer':
  if r.get('from')==HOT and tl=='unlabeled':agg['hotwallet_to_unlabeled']+=amt
  if fl=='unlabeled' and r.get('to')==HOT:agg['unlabeled_to_hotwallet']+=amt
  if fl not in ('unlabeled',) and tl=='unlabeled':agg['labeled_to_unlabeled']+=amt
  if fl=='unlabeled' and tl!='unlabeled':agg['unlabeled_to_labeled']+=amt
  if fl=='unlabeled' and tl=='unlabeled':agg['unlabeled_to_unlabeled']+=amt
 rows.append({'utc':r.get('block_timestamp_utc'),'type':typ,'amount_raw_units':amt,'from_label':fl,'to_label':tl,'tx':r.get('transaction_hash')})
venue_status={}
muub=(latest_venue.get('venues') or {}).get('MUUB') or {}
for name,item in muub.items():
 if isinstance(item,dict):
  status=item.get('operational_status') or (item.get('rows') or {}).get('MUUB') if isinstance(item.get('rows'),dict) else item.get('operational_status')
  if status:venue_status[name]=status
row={'event_type':'muu_last_cutoff_withdrawal_segmentation','research_only':True,'live_trading_authorized':False,'captured_utc':now.isoformat(),'window_start_utc':start.isoformat(),'transfer_rows':len(transfers),'transfer_type_rows':rows,'aggregate_raw_units':agg,'latest_supply':{'captured_utc':latest_supply.get('captured_utc'),'total_supply_raw_units':latest_supply.get('total_supply_raw_units'),'hotwallet_raw_units':(latest_supply.get('labeled_balances') or {}).get('hotwallet',{}).get('raw_balance'),'unlabeled_raw_units':latest_supply.get('unlabeled_raw_units'),'multiplier_effective_at':(latest_supply.get('contract_state') or {}).get('multiplier_effective_at'),'token_paused':(latest_supply.get('control_state') or {}).get('token_paused')},'rwa_dynamic':(latest_rwa.get('dynamic') or {}).get('MUU'),'external_transfer_status':venue_status,'hotcoin_status':(muub.get('hotcoin') or {}).get('operational_status'),'interpretation_inputs':{'public_self_custody_migration_observed':agg['hotwallet_to_unlabeled']>0 or agg['labeled_to_unlabeled']>0,'external_unlabeled_movement_observed':agg['unlabeled_to_unlabeled']>0}}
payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False);row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
out=ART/'muu_last_cutoff_withdrawal_segmentation.jsonl'
with out.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps({k:row[k] for k in ['captured_utc','transfer_rows','aggregate_raw_units','latest_supply','interpretation_inputs','sha256']},indent=2,allow_nan=False))
