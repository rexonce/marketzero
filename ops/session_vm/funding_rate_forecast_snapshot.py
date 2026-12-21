import json,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,'/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.freeze_leveraged_decay_spot_shadow import latest_row
SYMBOLS=['SKDDUSDT','SKUUUSDT','SOXLUSDT','SOXSUSDT','TQQQUSDT','SQQQUSDT','QQQUSDT','SKHYUSDT','INTCUSDT','INTWUSDT','MRVLUSDT','MVLLUSDT','MUUUSDT','MUUSDT','SNDKUSDT','SNXXUSDT']
D=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/funding_rate_forecast_freeze.jsonl')
now_ms=int(datetime.now(timezone.utc).timestamp()*1000)
rows=[];missing=[]
for symbol in SYMBOLS:
 try:
  r=latest_row(D,'binance_execution_stream',symbol,now_ms,lambda x:x.get('event')=='markPriceUpdate')
  data=r.get('data') or {};boundary=int(data.get('T'))
  rows.append({'symbol':symbol,'rate':float(data.get('r')),'mark_price':float(data.get('p')),'next_funding_ms':boundary,'minutes_to_settlement':(boundary-now_ms)/60000.0,'observed_ms':int(float(r.get('recv_unix'))*1000)})
 except Exception as e:missing.append({'symbol':symbol,'error':type(e).__name__})
row={'freeze_type':'funding_rate_forecast_v0_1','research_only':True,'live_trading_authorized':False,'frozen_utc':datetime.now(timezone.utc).isoformat(),'method':'append-only causal snapshot of current venue funding-rate forecast r, next settlement timestamp, mark price, and minutes remaining; final settlement accuracy is evaluated later','rows':rows,'missing':missing}
canon=json.dumps(row,sort_keys=True,separators=(',',':'));row['freeze_sha256']=hashlib.sha256(canon.encode()).hexdigest()
with OUT.open('a') as h:h.write(json.dumps(row,sort_keys=True)+'\n')
print(row['frozen_utc'],row['freeze_sha256'],len(rows),'missing',len(missing))
