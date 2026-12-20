import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path

def parse_ts(s):
 return datetime.fromisoformat(str(s).replace('Z','+00:00'))

inp=Path(sys.argv[1] if len(sys.argv)>1 else '/home/ubuntu/repos/marketzero/artifacts/muu_dynamic_multiplier_forecasts.jsonl')
outp=Path(sys.argv[2] if len(sys.argv)>2 else '/home/ubuntu/repos/marketzero/artifacts/muu_dynamic_multiplier_forecast_classifier_input.jsonl')
cutoff=parse_ts('2026-12-17T01:00:00Z')
rows=[]
for line in inp.open(errors='ignore'):
 try:r=json.loads(line)
 except:continue
 try:
  if parse_ts(r.get('frozen_utc')) < cutoff and r.get('predicted_increment_bp'):
   rows.append(r)
 except Exception:pass
if not rows:raise SystemExit('no causal pre-activation dynamic forecast rows')
r=max(rows,key=lambda x:parse_ts(x['frozen_utc']))
p=r['predicted_increment_bp']
# ±2% bands reflect the validated conversion-model error scale plus last-minute conversion-price uncertainty.
def band(x):return [x*0.98,x*1.02]
out={
 'event_type':'muu_dynamic_multiplier_classifier_input',
 'symbol':'MUU',
 'bstock_symbol':'MUUB',
 'source_dynamic_forecast_sha256':r.get('sha256'),
 'source_dynamic_forecast_utc':r.get('frozen_utc'),
 'forecast_increment_bp':{
  'no_withholding_range':band(float(p['gross_no_dilution'])),
  'withholding_30pct_range':band(float(p['withheld30_no_dilution'])),
  'gross_global_dilution_point':float(p['gross_global_dilution_at_current_supply']),
  'withheld30_global_dilution_point':float(p['withheld30_global_dilution_at_current_supply']),
 },
 'conversion_price_proxy':r.get('conversion_price_proxy'),
 'official_amount_usd':r.get('dividend_per_underlying'),
 'freeze_type':'muu_dynamic_multiplier_classifier_input',
 'version':'dynamic_preactivation_v1',
 'total_supply_raw_units_at_forecast':r.get('total_supply_raw_units'),
 'causal_note':'built only from dynamic forecast rows strictly before the 2026-12-17T01:00Z activation cutoff',
 'research_only':True,
 'live_trading_authorized':False,
}
payload=json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False)
out['row_sha256']=hashlib.sha256(payload.encode()).hexdigest()
outp.parent.mkdir(parents=True,exist_ok=True)
with outp.open('w') as f:f.write(json.dumps(out,sort_keys=True)+'\n')
print(json.dumps({'out':str(outp),'source_utc':out['source_dynamic_forecast_utc'],'sha256':out['row_sha256']},indent=2))
