import json,time,requests,datetime,os
RPC='https://bsc.api.pocket.network'
BRPC='https://bsc.publicnode.com'
CONTRACTS={'MUU':'0x0bb3fa77e0809f42948e435f04883c25415e8263','CRM':'0x8c433eca1be0e2a357015602f63751c768f6f643','SPY':'0x7138b48df7d98d7e3cc221bfe7192d0a178182d8'}
TOPIC='0x2205df4534432b2f60654a3fdb48737ffdaf3e9edb1a498bd985bc026b15b055'
OUT='/home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_watch_events.jsonl'
seen=set()
if os.path.exists(OUT):
 for line in open(OUT):
  try:
   r=json.loads(line);seen.add((r.get('transaction_hash'),r.get('log_index')))
  except:pass

def rpc(url,method,params):
 r=requests.post(url,json={'jsonrpc':'2.0','id':1,'method':method,'params':params},timeout=15)
 r.raise_for_status();p=r.json()
 if 'error' in p:raise RuntimeError(p['error'])
 return p['result']
def words(data):
 raw=data[2:] if data.startswith('0x') else data
 return [int(raw[i:i+64],16) for i in range(0,len(raw),64) if len(raw[i:i+64])==64]
while True:
 try:
  latest=int(rpc(BRPC,'eth_blockNumber',[]),16)
  start=max(0,latest-499)
  logs=[]
  for sym,contract in CONTRACTS.items():
   for lg in rpc(RPC,'eth_getLogs',[{'fromBlock':hex(start),'toBlock':hex(latest),'address':contract,'topics':[TOPIC]}]): lg['_symbol']=sym; lg['_contract']=contract; logs.append(lg)
  for log in logs:
   key=(log.get('transactionHash'),int(log.get('logIndex','0x0'),16))
   if key in seen:continue
   vals=words(log.get('data','0x'))
   bn=int(log['blockNumber'],16)
   block=rpc(BRPC,'eth_getBlockByNumber',[hex(bn),False])
   bt=int(block['timestamp'],16)
   row={'event_type':'bstock_multiplier_exact_event','research_only':True,'symbol':log.get('_symbol'),'contract':log.get('_contract'),'block_number':bn,'transaction_hash':log.get('transactionHash'),'log_index':key[1],'old_multiplier':vals[0]/1e18,'new_multiplier':vals[1]/1e18,'effective_at_unix':vals[2],'effective_at_utc':datetime.datetime.fromtimestamp(vals[2],datetime.timezone.utc).isoformat(),'block_unix':bt,'block_utc':datetime.datetime.fromtimestamp(bt,datetime.timezone.utc).isoformat(),'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'lead_seconds':vals[2]-bt,'scan_mode':'recent_block_poll'}
   with open(OUT,'a') as f:f.write(json.dumps(row,sort_keys=True)+'\n')
   seen.add(key)
   print('EVENT',row,flush=True)
  print(datetime.datetime.now(datetime.timezone.utc).isoformat(),'scanned',start,latest,'events',len(logs),flush=True)
 except Exception as e:
  print(datetime.datetime.now(datetime.timezone.utc).isoformat(),'ERR',repr(e),flush=True)
 time.sleep(30)
