import json,sys,math
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,'/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.leveraged_decay_perp_paper import parse_ms,iso_ms
ART=Path('/home/ubuntu/repos/marketzero/artifacts')

def rows(path):
 return [json.loads(x) for x in open(path) if x.strip()] if path.exists() else []

def actual_rates(boundary_ms):
 out={}
 for archive,source in [(ART/'paired_leveraged_decay_funding_event_archive.jsonl','paired_archive'),(ART/'generic_funding_event_archive.jsonl','generic_tailer')]:
  for line in rows(archive):
   if int(line.get('boundary_ms',0))==boundary_ms:
    out[line['symbol']]={'rate':float(line['rate']),'mark_price':float(line['price']),'observed_ms':int(line['observed_ms']),'source':source}
 events=rows(ART/'leveraged_decay_perp_forward_events.jsonl')
 for ev in events:
  if ev.get('event_type')=='leveraged_decay_paper_funding' and parse_ms(ev.get('boundary_utc','1970-01-01T00:00:00Z'))==boundary_ms:
   for row in ev.get('rows',[]):out[row['symbol']]={'rate':float(row['funding_rate']),'mark_price':float(row['mark_price']),'source':'underlying_monitor'}
 return out

def slope30(history,symbol,t):
 vals=[]
 for snap in history:
  if parse_ms(snap['frozen_utc'])>t:continue
  for row in snap.get('rows',[]):
   if row['symbol']==symbol:vals.append((parse_ms(snap['frozen_utc']),float(row['rate'])))
 vals=vals[-7:]
 if len(vals)<3:return None
 (t0,v0),(t1,v1)=vals[0],vals[-1]
 dt=(t1-t0)/60000
 return (v1-v0)/dt if dt>0 else None

def evaluate(boundary_ms):
 forecasts=rows(ART/'funding_rate_forecast_freeze.jsonl')
 actual=actual_rates(boundary_ms)
 policy=json.loads((ART/'funding_rate_forecast_model_policy_freeze.jsonl').read_text().strip().splitlines()[-1])
 rows_out=[]
 for snap in forecasts:
  t=parse_ms(snap['frozen_utc'])
  if t>=boundary_ms:continue
  for row in snap.get('rows',[]):
   if int(row.get('next_funding_ms'))!=boundary_ms or row['symbol'] not in actual:continue
   r=float(row['rate']);minutes=(boundary_ms-t)/60000
   sl=slope30(forecasts,row['symbol'],t)
   preds={'carry':r}
   if sl is not None:
    preds['slope30_linear']=r+sl*minutes
    preds['horizon_normalized_slope']=r+sl*minutes*min(1,minutes/480)
   act=actual[row['symbol']]['rate']
   rows_out.append({'symbol':row['symbol'],'frozen_utc':snap['frozen_utc'],'minutes_before':minutes,'actual_rate':act,'predictions':{k:v-act for k,v in preds.items()},'snapshot_hash':snap.get('freeze_sha256')})
 summary={}
 for model in ['carry','slope30_linear','horizon_normalized_slope']:
  vals=[x['predictions'][model] for x in rows_out if model in x['predictions']]
  if vals:summary[model]={'n':len(vals),'mae_bp':sum(abs(x) for x in vals)/len(vals)*1e4,'rmse_bp':math.sqrt(sum(x*x for x in vals)/len(vals))*1e4,'bias_bp':sum(vals)/len(vals)*1e4}
 out={'event_type':'funding_rate_forecast_evaluation_v0_1','research_only':True,'captured_utc':iso_ms(int(datetime.now(timezone.utc).timestamp()*1000)),'boundary_utc':iso_ms(boundary_ms),'boundary_ms':boundary_ms,'policy_sha256':policy.get('freeze_sha256'),'actual_rates':actual,'summary':summary,'rows':rows_out}
 with (ART/'funding_rate_forecast_evaluations.jsonl').open('a') as h:h.write(json.dumps(out,sort_keys=True)+'\n')
 print(json.dumps(summary,indent=2,sort_keys=True));print('rows',len(rows_out),'actual',len(actual))
if __name__=='__main__':
 evaluate(int(sys.argv[1]) if len(sys.argv)>1 else 1797523200000)
