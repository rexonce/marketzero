#!/bin/bash
# Evaluate frozen impact-premium forecasts after each 8h funding settlement.
set -u
WORKDIR=/home/ubuntu/repos/marketzero-impact-premium
ART=/home/ubuntu/repos/marketzero/artifacts
STATE=$ART/binance_impact_funding_forecast_freeze.jsonl
while true; do
  eval_info=$(python - <<'PY'
from datetime import datetime,timezone,timedelta
now=datetime.now(timezone.utc)
epoch=datetime(1970,1,1,tzinfo=timezone.utc)
period=timedelta(hours=8)
nowms=int((now-epoch).total_seconds()*1000)
periodms=int(period.total_seconds()*1000)
settle=(nowms//periodms)*periodms
age=(nowms-settle)/1000
print(settle, int(age), datetime.fromtimestamp(settle/1000,tz=timezone.utc).strftime('%Y%m%d_%H'))
PY
)
  read -r settle_ms age_sec stamp <<< "$eval_info"
  out="$ART/binance_impact_funding_forecast_eval_${stamp}.json"
  if [ "$age_sec" -ge 900 ] && [ ! -s "$out" ] && [ -s "$STATE" ]; then
    mapfile -t files < <(python - "$settle_ms" <<'PY'
import sys
from datetime import datetime,timezone,timedelta
settle=datetime.fromtimestamp(int(sys.argv[1])/1000,tz=timezone.utc)
start=settle-timedelta(hours=8)
cur=start.replace(minute=0,second=0,microsecond=0)
end=settle.replace(minute=0,second=0,microsecond=0)
while cur<=end:
 print(f"/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream/binance_execution_stream_{cur:%Y%m%d_%H}.jsonl")
 cur += timedelta(hours=1)
PY
)
    existing=()
    for f in "${files[@]}"; do
      if [ -f "$f" ]; then existing+=("$f"); elif [ -f "$f.gz" ]; then existing+=("$f.gz"); fi
    done
    if [ "${#existing[@]}" -gt 0 ]; then
      (cd "$WORKDIR" && python scripts/evaluate_binance_impact_funding_forecasts.py \
        --freeze-state "$STATE" --mark-paths "${existing[@]}" \
        --settlement-ms "$settle_ms" --out "$out" \
        >>/tmp/marketzero_impact_forecast_eval.log 2>&1)
    fi
  fi
  sleep 300
done
