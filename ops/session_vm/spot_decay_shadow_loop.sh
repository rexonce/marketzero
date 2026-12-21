#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/analyze_leveraged_decay_spot_shadow.py >/tmp/leveraged_decay_spot_shadow.log 2>&1
  sleep 60
done
