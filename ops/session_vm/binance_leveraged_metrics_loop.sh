#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/download_binance_equity_metrics.py \
    KORUUSDT MUUUSDT SOXLUSDT SOXSUSDT SQQQUSDT TMFUSDT TQQQUSDT UVXYUSDT INTWUSDT MVLLUSDT SKUUUSDT SKDDUSDT SNXXUSDT \
    --start 2026-06-01 --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_equity_metrics --workers 8 \
    >>/tmp/marketzero_leveraged_metrics.log 2>&1
  sleep 6h 8>&-
done
