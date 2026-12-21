#!/usr/bin/env bash
set -u
OUT=/home/ubuntu/repos/marketzero/artifacts/muu_holder_snapshots.jsonl
CONTRACT=0x0bb3fa77e0809f42948e435f04883c25415e8263
while true; do
python - <<'PY' >> "$OUT"
import requests,json,time,datetime
try:
 r=requests.get('https://api.binplorer.com/getTopTokenHolders/0x0bb3fa77e0809f42948e435f04883c25415e8263?apiKey=freekey&limit=100',timeout=15)
 row={'event_type':'muu_holder_snapshot','research_only':True,'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'captured_ms':int(time.time()*1000),'status_code':r.status_code}
 if r.status_code==200:
  x=r.json();row['holders']=[{'address':h['address'].lower(),'raw_balance':float(h['rawBalance'])/1e18,'share':h.get('share')} for h in x.get('holders',[])]
 else: row['error']=r.text[:300]
except Exception as e:row={'event_type':'muu_holder_snapshot','research_only':True,'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'captured_ms':int(time.time()*1000),'error':str(e)}
print(json.dumps(row,sort_keys=True))
PY
sleep 60
done
