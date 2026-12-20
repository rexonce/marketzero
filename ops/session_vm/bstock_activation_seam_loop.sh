#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/scan_bstock_activation_seams.py \
    --input /home/ubuntu/repos/marketzero/artifacts/binance_corporate_actions_forward.jsonl \
    --out /home/ubuntu/repos/marketzero/artifacts/bstock_activation_seams.jsonl \
    --min-severity watch >>/tmp/marketzero_bstock_activation_seams.log 2>&1
  sleep 900
done
