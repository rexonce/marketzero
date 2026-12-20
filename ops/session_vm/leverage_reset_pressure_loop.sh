#!/bin/bash
set -u
mkdir -p /tmp/leverage_reset_marks
while :; do
  day=$(date -u +%Y%m%d)
  nowsec=$(( (10#$(date -u +%H))*3600 + (10#$(date -u +%M))*60 + 10#$(date -u +%S) ))
  for target in 20:30 20:45 20:55 21:05; do
    hh=${target%:*};mm=${target#*:};tsec=$((10#$hh*3600+10#$mm*60))
    mark=/tmp/leverage_reset_marks/${day}_${target//:/}
    # Trigger in a five-minute catch-up window rather than requiring exact-minute scheduler alignment.
    if [ "$nowsec" -ge "$tsec" ] && [ "$nowsec" -lt $((tsec+300)) ] && [ ! -e "$mark" ]; then
      python /home/ubuntu/estimate_leverage_reset_actual_underlying.py "${day:0:4}-${day:4:2}-${day:6:2}T${target}:00Z" >>/tmp/leverage_reset_pressure_actual.log 2>>/tmp/leverage_reset_pressure_actual.err
      touch "$mark"
    fi
  done
  sleep 20
done
