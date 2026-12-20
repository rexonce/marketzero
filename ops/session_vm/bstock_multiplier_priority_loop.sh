#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/bstock_multiplier_recorder.py \
    --symbols MUU AVGO SQQQ TQQQ \
    --out /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_priority_snapshots.jsonl \
    --loop --interval-secs 15 --timeout-secs 8 \
    >>/tmp/marketzero_bstock_multiplier_priority.log 2>&1
  sleep 5
done
