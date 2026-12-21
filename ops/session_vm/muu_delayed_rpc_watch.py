#!/usr/bin/env python3
import time,json,requests
OUT='/home/ubuntu/repos/marketzero/artifacts/muu_delayed_state_alerts.jsonl'
C='0x0bb3fa77e0809f42948e435f04883c25415e8263'
SELS={'ui':'0xa60bf13d','new':'0xdc767007','pending':'0x6fe968a3'}
def call(sel):
 data={'to':C,'data':sel}
 r=requests.post('https://bsc.publicnode.com',json={'jsonrpc':'2.0','id':1,'method':'eth_call','params':[data,'latest']},timeout=5).json()
 x=r.get('result');return None if not x or x=='0x' else int(x,16)/1e18
seen=None;end=time.time()+6*3600
while time.time()<end:
 try:state={k:call(v) for k,v in SELS.items()}
 except Exception as e:state={'error':str(e)}
 if state!=seen:
  rec={'captured_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'muu_state':state,'event_type':'muu_delayed_state_alert','research_only':True,'live_trading_authorized':False}
  open(OUT,'a').write(json.dumps(rec,sort_keys=True)+'\n');print(json.dumps(rec),flush=True);seen=state
 time.sleep(1)
