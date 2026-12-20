#!/usr/bin/env python3
import time,json,requests,datetime as dt
from pathlib import Path
RPC='https://bsc.publicnode.com'
CONTRACTS={
 'CRM':'0x8c433eca1be0e2a357015602f63751c768f6f643',
 'SPY':'0x7138b48df7d98d7e3cc221bfe7192d0a178182d8',
 'MUU':'0x0bb3fa77e0809f42948e435f04883c25415e8263',
}
SELS={'ui_multiplier':'0xa60bf13d','new_ui_multiplier':'0xdc767007','pending':'0x6fe968a3','total_supply':'0x18160ddd'}
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_event_priority_extra.jsonl')
def words(h):
 raw=(h or '0x')[2:]
 return [int(raw[i:i+64],16) for i in range(0,len(raw),64)] if raw else []
def one(sym,addr):
 payload=[];keys=[]
 i=0
 for key,sel in SELS.items():
  payload.append({'jsonrpc':'2.0','id':i,'method':'eth_call','params':[{'to':addr,'data':sel},'latest']});keys.append(key);i+=1
 res=requests.post(RPC,json=payload,timeout=5).json()
 row={'symbol':sym,'contract':addr}
 for key,item in zip(keys,res):
  ws=words(item.get('result'))
  if key in ('ui_multiplier','new_ui_multiplier') and ws:row[key]=ws[0]/1e18
  elif key=='total_supply' and ws:row['total_supply_raw_units']=ws[0]/1e18
  elif key=='pending' and len(ws)>=2:
   row['pending_multiplier']=ws[0]/1e18 if ws[0] else None;row['pending_effective_at_unix']=ws[1] if ws[0] else None
 return row
while True:
 try:
  row={'event_type':'bstock_multiplier_snapshot','research_only':True,'captured_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'captured_ms':int(time.time()*1000),'symbols':{s:one(s,a) for s,a in CONTRACTS.items()}}
  OUT.parent.mkdir(parents=True,exist_ok=True)
  with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True)+'\n')
  print(row['captured_utc'],{s:(x.get('ui_multiplier'),x.get('new_ui_multiplier'),x.get('pending_multiplier')) for s,x in row['symbols'].items()},flush=True)
 except Exception as e:print('err',repr(e),flush=True)
 time.sleep(3)
