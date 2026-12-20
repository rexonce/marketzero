#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/condense_binance_leveraged_execution_tape.py \
    --raw-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_stream \
    --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_leveraged_execution_condensed \
    --symbols KORU,MUU,SOXL,SOXS,SQQQ,TMF,TQQQ,UVXY,INTW,MVLL,SKUU,SKDD,SNXX \
    --lookback-hours 4 \
    >>/tmp/marketzero_leveraged_condense.log 2>&1
  sleep 15
done
