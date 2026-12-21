#!/bin/bash
set -u
cd /home/ubuntu/repos/marketzero-crossvenue-basis
python scripts/freeze_leveraged_distribution_shadow.py \
  --calendar-paths /home/ubuntu/repos/marketzero/artifacts/nasdaq_dividend_calendar_forward.jsonl /home/ubuntu/repos/marketzero/artifacts/binance_corporate_actions_forward.jsonl /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_event_calendar.jsonl \
  --state-out /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_shadow_freeze.jsonl \
  --loop --interval-secs 900 >>/tmp/marketzero_leveraged_distribution_freeze.log 2>&1
