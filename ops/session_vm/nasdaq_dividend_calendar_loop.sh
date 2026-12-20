#!/bin/bash
set -u
cd /home/ubuntu/repos/marketzero-crossvenue-basis
while true; do
  start=$(date -u +%F)
  end=$(date -u -d '+14 days' +%F)
  python scripts/download_nasdaq_dividend_calendar.py \
    --start "$start" --end "$end" \
    --out /home/ubuntu/repos/marketzero/artifacts/nasdaq_dividend_calendar_forward.jsonl \
    --pause-secs 0.05 --timeout-secs 10 --workers 8 \
    >>/tmp/marketzero_nasdaq_dividend_calendar.log 2>&1
  sleep 900
done
