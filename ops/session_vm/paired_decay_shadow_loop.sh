#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/paired_leveraged_decay_shadow.py monitor >/tmp/paired_rebalance_monitor.log 2>&1
  python scripts/paired_leveraged_decay_shadow.py snapshot >/tmp/paired_decay_shadow.log 2>&1
  sleep 60
done
