#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/analyze_bstock_rwa_basis.py \
    --symbols MUU,AVGO,EWY,NVDA,CRCL,GOOGL,INTC,MRVL,MU,SQQQ,TQQQ,SOXL,SOXS \
    --horizons-secs 300,900,3600 \
    --out /home/ubuntu/repos/marketzero/artifacts/research_loop/bstock_rwa_basis_latest.json \
    >>/tmp/marketzero_bstock_rwa_basis.log 2>&1
  sleep 900
done
