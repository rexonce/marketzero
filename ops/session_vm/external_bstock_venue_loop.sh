#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/external_bstock_venue_recorder.py \
    --symbols MUUB \
    --out /home/ubuntu/repos/marketzero/artifacts/external_bstock_venue_snapshots.jsonl \
    --loop --interval-secs 30 --timeout-secs 8 \
    >>/tmp/marketzero_external_bstock_venues.log 2>&1
  sleep 5
done
