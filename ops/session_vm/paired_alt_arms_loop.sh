#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/paired_leveraged_decay_alternative_arms.py monitor >/tmp/paired_alt_monitor.log 2>&1
  python scripts/paired_leveraged_decay_alternative_arms.py snapshot >/tmp/paired_alt_snapshot.log 2>&1
  sleep 300
done
