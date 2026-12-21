#!/bin/bash
# Append point-in-time realized Hyperliquid funding rows for priority research symbols.
set -u
OUT=/home/ubuntu/repos/marketzero/artifacts/hyperliquid_funding_priority_forward.jsonl
SCRIPT=/home/ubuntu/repos/marketzero-crossvenue-basis/scripts/download_hyperliquid_funding_history.py
COINS='xyz:AVGO,xyz:MU,xyz:AMD,xyz:NVDA,xyz:GOOGL,xyz:CRCL,xyz:SOXL,xyz:SOXS,xyz:TSLA,xyz:MSTR'
exec 9>/tmp/hyperliquid_funding_priority.lock
flock -n 9 || exit 0
while true; do
  end_ms=$(( $(date +%s%3N) ))
  start_ms=$(( end_ms - 21600000 ))
  python "$SCRIPT" --coins "$COINS" --start-ms "$start_ms" --end-ms "$end_ms" --out "$OUT" >>/tmp/marketzero_hl_funding_priority.log 2>&1
  sleep 300 9>&-
done
