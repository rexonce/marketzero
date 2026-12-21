import json,time,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,'/home/ubuntu/repos/marketzero-crossvenue-basis')
from scripts.analyze_leveraged_decay_spot_shadow import append_funding_event_archive
SYMBOLS={'SKDDUSDT','SKUUUSDT','SOXLUSDT','SOXSUSDT','TQQQUSDT','SQQQUSDT','INTCUSDT','INTWUSDT','MRVLUSDT','MVLLUSDT','MUUUSDT','MUUSDT','SNDKUSDT','SNXXUSDT','QQQUSDT','SKHYUSDT'}
DIR=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/generic_funding_event_archive.jsonl')

def current_file():
 now=datetime.now(timezone.utc)
 return DIR/f'binance_execution_stream_{now:%Y%m%d_%H}.jsonl'

def iso(ms):return datetime.fromtimestamp(ms/1000,timezone.utc).isoformat()
last={};offsets={};pending=[]
while True:
 try:
  path=current_file()
  if not path.exists():time.sleep(1);continue
  key=str(path)
  if key not in offsets:
   try:offsets[key]=path.stat().st_size
   except OSError:offsets[key]=0
  with path.open('r',encoding='utf-8',errors='replace') as h:
   h.seek(offsets[key])
   lines=h.readlines()
   offsets[key]=h.tell()
  detected=int(time.time()*1000)
  events={}
  for line in lines:
   if 'markPriceUpdate' not in line:continue
   try:row=json.loads(line)
   except json.JSONDecodeError:continue
   if row.get('event')!='markPriceUpdate' or row.get('symbol') not in SYMBOLS:continue
   symbol=row['symbol'];data=row.get('data') or {}
   try:
    obs={'ms':int(float(row.get('recv_unix'))*1000),'symbol':symbol,'next_funding_ms':int(data['T']),'price':float(data['p']),'rate':float(data['r'])}
   except (KeyError,TypeError,ValueError):continue
   if int(obs['ms'])>=int(obs['next_funding_ms']):
    continue
   old=last.get(symbol)
   if old and int(old['next_funding_ms'])<int(obs['next_funding_ms']) and int(old['ms'])<int(old['next_funding_ms']):
    events.setdefault(symbol,[]).append({'boundary_ms':int(old['next_funding_ms']),'ms':int(old['ms']),'price':float(old['price']),'rate':float(old['rate'])})
   last[symbol]=obs
  if events:
   append_funding_event_archive(OUT,events,detected)
   for symbol,rows in events.items():
    for row in rows:print(iso(detected),'settlement',symbol,row['boundary_ms'],row['rate'],row['price'],flush=True)
 except Exception as e:
  print(iso(int(time.time()*1000)),'tailer_error',type(e).__name__,str(e),flush=True)
 time.sleep(0.5)
