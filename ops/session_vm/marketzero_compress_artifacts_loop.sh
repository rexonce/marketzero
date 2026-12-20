#!/bin/bash
# Compress inactive high-frequency research tapes; replay readers transparently support .jsonl.gz.
while true; do
  for dir in \
    /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream \
    /home/ubuntu/repos/marketzero/artifacts/binance_execution_stream \
    /home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream \
    /home/ubuntu/repos/marketzero/artifacts/binance_leveraged_execution_condensed; do
    [ -d "$dir" ] || continue
    find "$dir" -maxdepth 1 -type f -name '*.jsonl' -mmin +360 -print0 | xargs -0 -r -n 1 gzip -9
  done
  sleep 1800
done
