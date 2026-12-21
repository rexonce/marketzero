#!/bin/bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/replay_leveraged_distribution_decisions.py \
    --decision-path /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_policy_decisions.jsonl \
    --shadow-freeze-path /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_shadow_freeze.jsonl \
    --calendar-paths /home/ubuntu/repos/marketzero/artifacts/nasdaq_dividend_calendar_forward.jsonl /home/ubuntu/repos/marketzero/artifacts/binance_corporate_actions_forward.jsonl /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_event_calendar.jsonl \
    --futures-dir /home/ubuntu/repos/marketzero/artifacts/binance_leveraged_execution_condensed \
    --spot-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream \
    --multiplier-path /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_snapshots.jsonl \
    --exact-event-path /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_exact_events.jsonl \
    --out /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_policy_decision_replay.jsonl \
    >>/tmp/marketzero_leveraged_policy_replay.log 2>&1
  sleep 300
done
