#!/usr/bin/env python3
"""Measurement-only pending-mempool watcher for bStock multiplier updates."""
import asyncio,json,datetime as dt
from pathlib import Path
import websockets

URL='wss://bsc.publicnode.com'
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_mempool_events.jsonl')
CONTRACTS={
 '0x0bb3fa77e0809f42948e435f04883c25415e8263':'MUU',
 '0x8c433eca1be0e2a357015602f63751c768f6f643':'CRM',
 '0x7138b48df7d98d7e3cc221bfe7192d0a178182d8':'SPY',
}
OPERATOR='0xa42436335a41fa6c82cde224ae2b82c025027e5b'

def utc():return dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00','Z')
def write(row):
 row.setdefault('event_type','bstock_multiplier_mempool_candidate')
 row.setdefault('research_only',True)
 row.setdefault('live_trading_authorized',False)
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True)+'\n')
 print(json.dumps(row,sort_keys=True),flush=True)

def decode_input(data):
 out={}
 if not isinstance(data,str) or len(data)<10:return out
 out['method_id']=data[:10]
 if data[:10]=='0x93d32890' and len(data)>=138:
  try:
   mult=int(data[10:74],16)/1e18
   eff=int(data[74:138],16)
   out.update({'new_multiplier':mult,'effective_at_unix':eff,'effective_at_utc':dt.datetime.fromtimestamp(eff,dt.timezone.utc).isoformat().replace('+00:00','Z')})
  except Exception as e:out['decode_error']=str(e)
 return out

async def main():
 seen=set();request_id=2;pending={};inflight=set();sem=asyncio.Semaphore(8)
 while True:
  try:
   async with websockets.connect(URL,open_timeout=10,ping_interval=20,max_queue=10000) as ws:
    await ws.send(json.dumps({'jsonrpc':'2.0','id':1,'method':'eth_subscribe','params':['newPendingTransactions']}))
    async def fetch(h):
     nonlocal request_id
     async with sem:
      rid=request_id;request_id+=1;pending[rid]=h
      await ws.send(json.dumps({'jsonrpc':'2.0','id':rid,'method':'eth_getTransactionByHash','params':[h]}))
    while True:
     raw=await ws.recv()
     try:msg=json.loads(raw)
     except:continue
     if 'id' in msg and msg['id'] in pending:
      h=pending.pop(msg['id']);tx=msg.get('result')
      if tx:
       to=(tx.get('to') or '').lower();frm=(tx.get('from') or '').lower()
       decoded=decode_input(tx.get('input'))
       if (to in CONTRACTS and decoded.get('method_id')=='0x93d32890') or frm==OPERATOR:
        sym=CONTRACTS.get(to)
        row={'symbol':sym,'contract':to,'operator_from':frm,'transaction_hash':h,'pending_seen_utc':utc(),**decoded}
        write(row)
      continue
     params=msg.get('params') or {};res=params.get('result')
     if isinstance(res,str) and res.startswith('0x') and len(res)==66 and res not in seen:
      seen.add(res)
      if len(seen)>200000:seen.clear()
      t=asyncio.create_task(fetch(res));inflight.add(t);t.add_done_callback(inflight.discard)
  except Exception as e:
   write({'status':'watcher_reconnect','error':repr(e),'utc':utc()})
   await asyncio.sleep(2)

if __name__=='__main__':asyncio.run(main())
