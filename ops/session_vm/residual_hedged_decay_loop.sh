#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/residual_hedged_decay_shadow.py monitor >/tmp/residual_hedged_monitor.log 2>&1
  python scripts/residual_hedged_decay_shadow.py snapshot >/tmp/residual_hedged_snapshot.log 2>&1
  sleep 60
done
