#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/bstock_rwa_public_recorder.py \
    --symbols MUU \
    --out /home/ubuntu/repos/marketzero/artifacts/bstock_rwa_event_priority_snapshots.jsonl \
    --loop --interval-secs 10 --timeout-secs 5 --omit-assets \
    >>/tmp/marketzero_bstock_rwa_event.log 2>&1
  sleep 3
done
