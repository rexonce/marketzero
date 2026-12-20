#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/bstock_transfer_watch.py \
    --out /home/ubuntu/repos/marketzero/artifacts/bstock_transfer_events.jsonl \
    --state-path /home/ubuntu/repos/marketzero/artifacts/bstock_transfer_watch_state.json \
    --symbols MUU \
    --loop --interval-secs 30 --timeout-secs 8 \
    >>/tmp/marketzero_bstock_transfer_watch.log 2>&1
  sleep 5
done
