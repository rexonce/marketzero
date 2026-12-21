#!/usr/bin/env python3
"""Freeze final pre-activation MUU discriminant from causal public data. Research only."""
import json,hashlib,datetime as dt,subprocess,sys
from pathlib import Path

OUT=Path('/home/ubuntu/repos/marketzero/artifacts/muu_final_preactivation_discriminants.jsonl')
SUPPLY=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_supply_breakdown.jsonl')
COHORT=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_postrecord_cohort_analyses.jsonl')
TRANSFER=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_transfer_events.jsonl')
RECORD=138440.47121687
DIVIDEND=0.49981
BASE_BP=357.5178826895565
FROZEN_ENTRY_SPOT_VWAP=14.014438
RECORD_UTC='2026-12-10T01:00:00Z'

def ms(ts):return int(dt.datetime.fromisoformat(ts.replace('Z','+00:00')).timestamp()*1000)
def utcnow():return dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z')
def rows(path):
    if not path.exists():return []
    out=[]
    for line in path.open(errors='ignore'):
        try:out.append(json.loads(line))
        except:pass
    return out

def latest_market_reference():
    now=int(dt.datetime.now(dt.timezone.utc).timestamp()*1000)
    day=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d')
    hour=dt.datetime.now(dt.timezone.utc).hour
    spot=None;perp=None
    sp=Path(f'/home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s/binance_spot_leveraged_stream_{day}_{hour:02d}.jsonl')
    if sp.exists():
        for line in sp.open(errors='ignore'):
            try:r=json.loads(line)
            except:continue
            if r.get('symbol')=='MUU' and now-int(r.get('recv_ms',0))<120000:
                try:
                    bid=float(r['bids'][0][0]);ask=float(r['asks'][0][0]);spot={'mid':(bid+ask)/2,'utc':dt.datetime.fromtimestamp(int(r['recv_ms'])/1000,dt.timezone.utc).isoformat().replace('+00:00','Z')}
                except:pass
    pp=Path(f'/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream/binance_execution_stream_{day}_{hour:02d}.jsonl')
    if pp.exists():
        for line in pp.open(errors='ignore'):
            try:r=json.loads(line)
            except:continue
            if r.get('symbol')!='MUUUSDT':continue
            d=r.get('data') or {}
            try:
                if isinstance(d.get('b'),list):
                    bid=float(d['b'][0][0]);ask=float(d['a'][0][0])
                else:
                    bid=float(d['b']);ask=float(d['a'])
                t=int(float(d.get('E') or d.get('T') or 0))
            except:continue
            if t and now-t<120000:
                perp={'mid':(bid+ask)/2,'utc':dt.datetime.fromtimestamp(t/1000,dt.timezone.utc).isoformat().replace('+00:00','Z')}
    return {'spot':spot,'perp':perp}

def latest_supply():
    xs=[r for r in rows(SUPPLY) if r.get('event_type')=='bstock_supply_breakdown']
    return xs[-1] if xs else {}

def latest_cohort():
    xs=rows(COHORT)
    return xs[-1] if xs else {}

def burn_since(start_ms):
    total=0;count=0
    for r in rows(TRANSFER):
        if r.get('event_type')!='bstock_transfer' or r.get('symbol')!='MUU':continue
        if r.get('transfer_type')!='burn':continue
        t=int(float(r.get('block_timestamp_unix') or 0)*1000)
        if t>=start_ms:
            total+=float(r.get('amount_raw_units') or 0);count+=1
    return total,count

def main():
    supply=latest_supply();cohort=latest_cohort()
    current=float(supply.get('total_supply_raw_units') or supply.get('total_supply') or 0)
    if current<=0:
        # schema fallback: sum labeled + unlabeled if direct total absent
        vals=[]
        for key,value in (supply.get('balances') or {}).items():
            try:vals.append(float((value or {}).get('raw_balance') or 0))
            except:pass
        current=sum(vals)
    ratio=RECORD/current if current>0 else None
    market=latest_market_reference()
    reference_price=None
    if market.get('spot') and market.get('perp'):
        reference_price=(market['spot']['mid']+market['perp']['mid'])/2
    elif market.get('spot'):
        reference_price=market['spot']['mid']
    elif market.get('perp'):
        reference_price=market['perp']['mid']
    dynamic_base=DIVIDEND/reference_price*10000 if reference_price else None
    gross_dilution=dynamic_base*ratio if dynamic_base and ratio else None
    row={
        'event_type':'muu_final_preactivation_discriminant','freeze_type':'muu_final_preactivation_discriminant_v2','research_only':True,'live_trading_authorized':False,'frozen_utc':utcnow(),
        'record_raw_supply':RECORD,'record_utc':RECORD_UTC,'dividend_per_underlying':DIVIDEND,'legacy_fixed_reference_gross_no_dilution_bp':BASE_BP,'frozen_entry_spot_vwap':FROZEN_ENTRY_SPOT_VWAP,'frozen_entry_gross_credit_return_bp':DIVIDEND/FROZEN_ENTRY_SPOT_VWAP*10000,'frozen_entry_withheld30_credit_return_bp':0.7*DIVIDEND/FROZEN_ENTRY_SPOT_VWAP*10000,'market_reference':market,'dynamic_reference_price':reference_price,'reference_gross_no_dilution_bp':dynamic_base,
        'latest_supply_snapshot':supply,
        'preactivation_total_supply_raw_units':current,
        'activation_supply_ratio_record_to_current':ratio,
        'net_postrecord_supply_increase_raw_units':current-RECORD if current else None,
        'cohort_evidence':{k:cohort.get(k) for k in ['current_unlabeled_raw_units','postrecord_retained_lower_bound_raw_units','postrecord_retained_upper_bound_raw_units','labeled_to_unlabeled_migration_upper_bound_raw_units','sha256']},
        'scenario_increment_bp':{
            'gross_no_dilution':dynamic_base,
            'withheld30_no_dilution':dynamic_base*0.7 if dynamic_base else None,
            'legacy_fixed_gross_no_dilution':BASE_BP,
            'legacy_fixed_withheld30_no_dilution':BASE_BP*0.7,
            'gross_global_dilution_at_final_supply':gross_dilution,
            'withheld30_global_dilution_at_final_supply':gross_dilution*0.7 if gross_dilution else None,
        },
        'pre_registered_interpretation':{
            'supply_ratio_near_one':'operator reconciliation/burn neutralized post-record inventory before activation',
            'gross_no_dilution_with_ratio_below_one':'post-record inventory is excluded or off-chain entitlement overrides the global multiplier; otherwise it is over-credited',
            'gross_global_dilution':'one global mechanical dividend pool is spread across final supply, implying pre-record holders subsidize post-record inventory',
            'withheld30_variants':'same branches but with operational flat 30 percent withholding despite short-term capital-gain exemption evidence',
            'intermediate':'mixed adjustment, alternate conversion reference, fees, timing mismatch, or operator intervention',
        },
        'causal_note':'append-only final discriminant; uses only pre-activation public supply/cohort evidence and does not edit earlier freezes'
    }
    # nightly burn window so far
    burn,count=burn_since(ms('2026-12-16T23:20:00Z'))
    row['burn_window_evidence']={'start_utc':'2026-12-16T23:20:00Z','burn_count_so_far':count,'burned_raw_units_so_far':burn,'neutralizing_burn_proxy_raw_units':(current-RECORD) if current else None,'burn_ratio_vs_neutralizing_proxy':burn/(current-RECORD) if burn and current and current>RECORD else 0.0}
    payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)
    row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'frozen_utc':row['frozen_utc'],'supply':current,'ratio':ratio,'scenarios':row['scenario_increment_bp'],'burn':row['burn_window_evidence'],'cohort':row['cohort_evidence'],'sha256':row['sha256']},indent=2,allow_nan=False))
if __name__=='__main__':main()
