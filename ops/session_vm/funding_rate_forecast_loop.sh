#!/bin/bash
while true; do
  python /home/ubuntu/funding_rate_forecast_snapshot.py >>/tmp/funding_rate_forecast_loop.log 2>&1
  sleep 300
done
