#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/bstock_multiplier_recorder.py \
    --out /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_snapshots.jsonl \
    --loop --interval-secs 60 --timeout-secs 8 \
    >>/tmp/marketzero_bstock_multiplier.log 2>&1
  sleep 10
done
