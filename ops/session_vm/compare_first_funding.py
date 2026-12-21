import json,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,'/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.leveraged_decay_perp_paper import parse_ms,iso_ms
BOUNDARY=1797494400000
NOW_MS=int(datetime.now(timezone.utc).timestamp()*1000)
if NOW_MS < BOUNDARY + 5*60*1000:
    raise SystemExit("waiting for post-boundary funding evidence")
art=Path('/home/ubuntu/repos/marketzero/artifacts')
forecasts=[]
for line in open(art/'leveraged_decay_first_funding_forecast_freeze.jsonl'):
 try:r=json.loads(line)
 except:continue
 if r.get('freeze_type')=='leveraged_decay_first_funding_forecast_v0_2' and parse_ms(r['frozen_utc'])<BOUNDARY:
  forecasts.append(r)
forecasts.sort(key=lambda r:parse_ms(r['frozen_utc']))
if not forecasts:raise SystemExit('no forecasts')
latest_fc=forecasts[-1]
# actual paired
actual={'paired':{},'spot_hedged':{},'underlying_perp_hedged':{}}
status={}
def rows(f):
 return [json.loads(x) for x in open(f) if x.strip()]
pr=rows(art/'paired_leveraged_decay_shadow_events.jsonl')
pr=[r for r in pr if parse_ms(r.get('captured_utc'))>=BOUNDARY]
if pr:
 r=pr[-1];status['paired']={'captured_utc':r.get('captured_utc'),'status':r.get('status')}
 for x in r.get('rows',[]):
  actual['paired'][x['symbol']]={'cashflow_usd':sum(float(y['cashflow_usd']) for y in x.get('funding_rows',[]) if parse_ms(y['boundary_utc'])==BOUNDARY),'funding_rows':x.get('funding_rows',[])}
sr=rows(art/'leveraged_decay_spot_shadow_events.jsonl')
sr=[r for r in sr if parse_ms(r.get('captured_utc'))>=BOUNDARY]
if sr:
 r=sr[-1];status['spot_hedged']={'captured_utc':r.get('captured_utc'),'status':r.get('status'),'funding_missing':r.get('funding_missing')}
 for group in r.get('funding_rows',[]):
  if parse_ms(group.get('boundary_utc'))==BOUNDARY:
   for x in group.get('rows',[]):actual['spot_hedged'][x['symbol']]={'cashflow_usd':x['cashflow_usd'],'funding_rows':[x]}
ur=rows(art/'leveraged_decay_perp_forward_events.jsonl')
ur=[r for r in ur if r.get('event_type')=='leveraged_decay_paper_funding' and parse_ms(r.get('boundary_utc','1970-01-01T00:00:00Z'))==BOUNDARY]
if ur:
 r=ur[-1];status['underlying_perp_hedged']={'boundary_utc':r.get('boundary_utc'),'status':r.get('status')}
 for x in r.get('rows',[]):actual['underlying_perp_hedged'][x['symbol']]={'cashflow_usd':x['cashflow_usd'],'funding_rows':[x]}
# compare latest forecast and horizon ladder errors
out={'event_type':'leveraged_decay_first_funding_comparison_v0_1','research_only':True,'captured_utc':iso_ms(int(datetime.now(timezone.utc).timestamp()*1000)),'boundary_utc':iso_ms(BOUNDARY),'status':status,'arms':{},'forecast_ladder':[]}
for arm in actual:
 frows=[x for x in latest_fc['positions'] if x['arm']==arm]
 f_total=sum(x['forecast_cashflow_usd'] for x in frows)
 a_total=sum(x['cashflow_usd'] for x in actual[arm].values())
 out['arms'][arm]={'forecast_usd':f_total,'actual_usd':a_total,'error_usd':a_total-f_total,'symbols':{}}
 for x in frows:
  a=actual[arm].get(x['symbol'],{}).get('cashflow_usd')
  out['arms'][arm]['symbols'][x['symbol']]={'forecast':x['forecast_cashflow_usd'],'actual':a,'error':None if a is None else a-x['forecast_cashflow_usd'],'forecast_rate':x['rate']}
for fc in forecasts:
 err={}
 for arm in actual:
  ft=sum(x['forecast_cashflow_usd'] for x in fc['positions'] if x['arm']==arm)
  at=sum(x['cashflow_usd'] for x in actual[arm].values())
  err[arm]=at-ft
 out['forecast_ladder'].append({'frozen_utc':fc['frozen_utc'],'minutes_before':(BOUNDARY-parse_ms(fc['frozen_utc']))/60000,'errors_usd':err,'hash':fc['freeze_sha256']})
path=art/'leveraged_decay_first_funding_comparison.jsonl'
with path.open('a') as h:h.write(json.dumps(out,sort_keys=True)+'\n')
print(json.dumps(out['arms'],indent=2,sort_keys=True));print('status',status)
