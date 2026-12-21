#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  for ex_date in 2026-12-17 2026-12-23 2026-12-28 2026-12-29; do
    python scripts/freeze_leveraged_distribution_decisions.py \
      --shadow-freeze-path /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_shadow_freeze.jsonl \
      --calendar-paths /home/ubuntu/repos/marketzero/artifacts/nasdaq_dividend_calendar_forward.jsonl /home/ubuntu/repos/marketzero/artifacts/binance_corporate_actions_forward.jsonl /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_event_calendar.jsonl \
      --forecast-path /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_ensemble_forecast_freeze.jsonl \
      --futures-dir /home/ubuntu/repos/marketzero/artifacts/binance_leveraged_execution_condensed \
      --spot-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream \
      --multiplier-snapshot-path /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_snapshots.jsonl \
      --perp-depth-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream \
      --ex-date "$ex_date" \
      --out /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_policy_decisions.jsonl \
      >>/tmp/marketzero_leveraged_policy_decisions.log 2>&1
  done
  sleep 60
done
