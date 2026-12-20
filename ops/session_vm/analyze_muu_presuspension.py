import json,sys,datetime,hashlib
from pathlib import Path

ART=Path('/home/ubuntu/repos/marketzero/artifacts')
now=datetime.datetime.now(datetime.timezone.utc)
lookback_secs=float(sys.argv[1]) if len(sys.argv)>1 else 4*3600
cutoff=now.timestamp()-lookback_secs
labels={
 '0x52854a35cf896a57b3a861ba7fbd2171f2445ef2':'hotwallet',
 '0x5948602680fe4aea08d98302337a2715b3aadad1':'minting',
 '0xc94e485510c458860f89d23dcb8dd34bd10e6b8b':'redemption',
 '0xa42436335a41fa6c82cde224ae2b82c025027e5b':'issuer_operator',
 '0x45e35fe982f3869221b222abea372fa97aa7679d':'admin',
 '0x5a52e96bacdabb82fd05763e25335261b270efcb':'binance_cold28',
 '0xed9b63d1d4efa9ae415854486400c9354227bcdd':'binance_deposit_ceffu',
 '0xe2588c219697f520757b82f5b0119d72bddc0e13':'bstock_custody_proxy',
 '0x1d40c7717b8c43f877644ba86ec353bdc35c03dc':'binance138',
 '0x0000000000000000000000000000000000000000':'zero',
}
def lab(a):return labels.get(str(a).lower(),'unlabeled')
def rows(name):
 p=ART/name
 return [json.loads(x) for x in p.open()] if p.exists() else []
transfers=[]
for r in rows('bstock_transfer_events.jsonl'):
 if r.get('event_type')!='bstock_transfer' or r.get('symbol')!='MUU':continue
 if float(r.get('block_timestamp_unix') or 0)>=cutoff:transfers.append(r)
supply_rows=[r for r in rows('bstock_supply_breakdown.jsonl') if r.get('symbol')=='MUU']
latest_supply=supply_rows[-1] if supply_rows else {}
prev_supply=next((r for r in reversed(supply_rows) if float(r.get('captured_ms') or 0)/1000<=cutoff),None)
rwa_rows=rows('bstock_rwa_event_priority_snapshots.jsonl')
latest_rwa=rwa_rows[-1] if rwa_rows else {}
venue_rows=rows('external_bstock_venue_snapshots.jsonl')
latest_venue=venue_rows[-1] if venue_rows else {}
summary={
 'event_type':'muu_presuspension_segmentation_check','research_only':True,'captured_utc':now.isoformat(),'lookback_secs':lookback_secs,
 'latest_total_supply_raw_units':latest_supply.get('total_supply_raw_units'),
 'lookback_start_total_supply_raw_units':(prev_supply or {}).get('total_supply_raw_units'),
 'latest_unlabeled_raw_units':latest_supply.get('unlabeled_raw_units'),
 'lookback_start_unlabeled_raw_units':(prev_supply or {}).get('unlabeled_raw_units'),
 'latest_labeled_balances':latest_supply.get('labeled_balances'),
 'latest_contract_state':latest_supply.get('contract_state'),
 'latest_control_state':latest_supply.get('control_state'),
 'latest_rwa_dynamic':(latest_rwa.get('dynamic') or {}).get('MUU'),
 'latest_market_status':latest_rwa.get('market_status'),
 'latest_external_venues':(latest_venue.get('venues') or {}).get('MUUB'),
 'transfer_count':len(transfers),
 'minted_raw_units':sum(float(r.get('amount_raw_units') or 0) for r in transfers if r.get('transfer_type')=='mint'),
 'burned_raw_units':sum(float(r.get('amount_raw_units') or 0) for r in transfers if r.get('transfer_type')=='burn'),
 'nonzero_transfers':[],
 'unlabeled_inflow_raw_units':0.0,
 'unlabeled_outflow_raw_units':0.0,
 'largest_unlabeled_inflows':[],
}
for r in transfers:
 if r.get('transfer_type')=='transfer':
  amt=float(r.get('amount_raw_units') or 0)
  fl,tl=lab(r.get('from')),lab(r.get('to'))
  if tl=='unlabeled' and fl!='unlabeled':summary['unlabeled_inflow_raw_units']+=amt
  if fl=='unlabeled' and tl!='unlabeled':summary['unlabeled_outflow_raw_units']+=amt
  summary['nonzero_transfers'].append({'utc':r.get('block_timestamp_utc'),'amount_raw_units':amt,'from_label':fl,'to_label':tl,'tx':r.get('transaction_hash')})
summary['largest_unlabeled_inflows']=sorted([x for x in summary['nonzero_transfers'] if x['to_label']=='unlabeled'],key=lambda x:x['amount_raw_units'],reverse=True)[:10]
canonical=json.dumps(summary,sort_keys=True,separators=(',',':'))
summary['sha256']=hashlib.sha256(canonical.encode()).hexdigest()
out=ART/'muu_presuspension_segmentation_checks.jsonl'
with out.open('a') as f:f.write(json.dumps(summary,sort_keys=True)+'\n')
print(json.dumps({k:summary[k] for k in ('captured_utc','latest_total_supply_raw_units','latest_unlabeled_raw_units','minted_raw_units','burned_raw_units','unlabeled_inflow_raw_units','unlabeled_outflow_raw_units','transfer_count','sha256')},indent=2))
