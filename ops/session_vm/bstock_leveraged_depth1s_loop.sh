#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-spot-execution || exit 1
exec python scripts/binance_spot_execution_recorder.py \
  --depth-symbols MUU,TQQQ,SQQQ,SOXL,SOXS,TMF,KORU,UVXY,INTW,MVLL,SKUU,SKDD,SNXX,AGPU,DRAM,AVGO,EWY,QQQ,SMH,VST,STX,CRM,SPY \
  --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s \
  --quote-interval-secs 5 \
  --depth-interval-secs 1 \
  --depth-limit 5 \
  --trade-interval-secs 5 \
  --max-workers 23
