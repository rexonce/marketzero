import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,'/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.freeze_leveraged_decay_spot_shadow import latest_row
from scripts.leveraged_decay_perp_paper import iso_ms
mark=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream')
ms=int(datetime.now(timezone.utc).timestamp()*1000)
positions=[]
pp=[json.loads(x) for x in open('/home/ubuntu/repos/marketzero/artifacts/leveraged_decay_perp_forward_freeze.jsonl') if x.strip()][-1]
for tr in pp.get('opening_trades',[]): positions.append({'arm':'underlying_perp_hedged','symbol':tr['symbol'],'quantity':tr['signed_quantity'],'source':'perp opening trade'})
p=[json.loads(x) for x in open('/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_shadow_freeze.jsonl') if x.strip()][-1]
for o in p['openings']:
 if o.get('status')=='frozen':
  for leg,x in o['legs'].items(): positions.append({'arm':'paired','symbol':x['symbol'],'quantity':x['short_quantity'],'source':'paired freeze'})
sp=[json.loads(x) for x in open('/home/ubuntu/repos/marketzero/artifacts/leveraged_decay_spot_shadow_freeze.jsonl') if x.strip()][-1]
for o in sp['openings']:
 if o.get('status')=='frozen':positions.append({'arm':'spot_hedged','symbol':o['leveraged_symbol'],'quantity':o['leveraged_short_quantity'],'source':'spot freeze'})
forecasts=[]
for pos in positions:
 r=latest_row(mark,'binance_execution_stream',pos['symbol'],ms,lambda x:x.get('event')=='markPriceUpdate')
 if not r:continue
 d=r['data'];price=float(d['p']);rate=float(d['r']);cf=-float(pos['quantity'])*price*rate
 forecasts.append({**pos,'price':price,'rate':rate,'next_funding_ms':int(d['T']),'forecast_cashflow_usd':cf,'observed_utc':r.get('observed_at') or r.get('captured_at')})
row={'freeze_type':'leveraged_decay_first_funding_forecast_v0_2','research_only':True,'live_trading_authorized':False,'frozen_utc':iso_ms(ms),'method':'latest causal markPriceUpdate funding rate and mark price multiplied by immutable pre-funding paper quantities','positions':forecasts,'arm_forecast_cashflow_usd':{}}
for f in forecasts:row['arm_forecast_cashflow_usd'][f['arm']]=row['arm_forecast_cashflow_usd'].get(f['arm'],0)+f['forecast_cashflow_usd']
canon=json.dumps(row,sort_keys=True,separators=(',',':'));row['freeze_sha256']=hashlib.sha256(canon.encode()).hexdigest()
out=Path('/home/ubuntu/repos/marketzero/artifacts/leveraged_decay_first_funding_forecast_freeze.jsonl');out.open('a').write(json.dumps(row,sort_keys=True)+'\n')
print(row['frozen_utc'],row['freeze_sha256'],row['arm_forecast_cashflow_usd'])
