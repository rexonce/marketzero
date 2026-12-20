#!/bin/bash
# Research-only impact-premium funding forecast freezer.
set -u
DEPTH_DIR=/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream
MARK_DIR=/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream
STATE=/home/ubuntu/repos/marketzero/artifacts/binance_impact_funding_forecast_freeze.jsonl
WORKDIR=/home/ubuntu/repos/marketzero-impact-premium
exec 9>/tmp/impact_funding_forecast.lock
flock -n 9 || exit 0
while true; do
  hour=$((10#$(date -u +%H)))
  if [ "$hour" -lt 8 ]; then start_hour=0; elif [ "$hour" -lt 16 ]; then start_hour=8; else start_hour=16; fi
  day=$(date -u +%Y%m%d)
  depth_files=()
  mark_files=()
  for ((h=start_hour; h<=hour; h++)); do
    suffix=$(printf '%02d' "$h")
    df="$DEPTH_DIR/binance_execution_stream_${day}_${suffix}.jsonl"
    mf="$MARK_DIR/binance_execution_stream_${day}_${suffix}.jsonl"
    [ -f "$df" ] && depth_files+=("$df")
    [ -f "$mf" ] && mark_files+=("$mf")
  done
  if [ "${#depth_files[@]}" -gt 0 ] && [ "${#mark_files[@]}" -gt 0 ]; then
    depth_args=(--depth-paths "${depth_files[@]}")
    mark_args=(--mark-paths "${mark_files[@]}")
    (cd "$WORKDIR" && python scripts/freeze_binance_impact_funding_forecast.py "${depth_args[@]}" "${mark_args[@]}" --symbols "NVDA,MU,AMD,TSLA,CRCL,SNDK,GOOGL,INTC,MRVL,EWY,SKDD,SKUU,SOXL,SOXS,TQQQ,SQQQ,INTW,MVLL,MUU,SNXX,QQQ,SKHY" --state-out "$STATE" >> /tmp/marketzero_impact_forecast_freeze.log 2>&1)
  fi
  sleep 900 9>&-
done
