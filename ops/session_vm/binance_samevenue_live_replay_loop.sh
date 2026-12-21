#!/bin/bash
set -euo pipefail
IMPACT=/home/ubuntu/repos/marketzero-impact-premium
ART=/home/ubuntu/repos/marketzero/artifacts
DECISIONS=$ART/binance_samevenue_forward/decisions.jsonl
LATEST=/tmp/binance_samevenue_latest_decision.jsonl
CONDENSED=$ART/binance_samevenue_condensed_forward
while true; do
  if [ -s "$DECISIONS" ]; then
    symbols=$(python - <<'PY'
import json
r=json.loads(open('/home/ubuntu/repos/marketzero/artifacts/binance_samevenue_forward/decisions.jsonl').read().splitlines()[-1])
syms=sorted({s for p in (r.get('portfolios') or {}).values() for s,w in (p.get('weights') or {}).items() if float(w)!=0})
print(','.join(syms))
PY
)
    if [ -n "$symbols" ]; then
      if [ -f "$CONDENSED/.symbols" ] && [ "$(cat "$CONDENSED/.symbols")" != "$symbols" ]; then
        rm -rf "$CONDENSED"
      fi
      mkdir -p "$CONDENSED"
      printf '%s' "$symbols" > "$CONDENSED/.symbols"
      python "$IMPACT/scripts/condense_binance_samevenue_tape.py" \
        --symbols "$symbols" \
        --futures-paths "$ART/binance_execution_stream/binance_execution_stream_*.jsonl" "$ART/binance_execution_stream/binance_execution_stream_*.jsonl.gz" \
        --spot-paths "$ART/binance_spot_execution_stream/binance_spot_execution_stream_*.jsonl" "$ART/binance_spot_execution_stream/binance_spot_execution_stream_*.jsonl.gz" \
        --out-dir "$CONDENSED" --refresh-current >/tmp/binance_samevenue_condense_latest.json
      python "$IMPACT/scripts/replay_binance_samevenue_live_forward.py" \
        --decisions "$DECISIONS" \
        --futures-paths "$CONDENSED/binance_execution_stream_*.jsonl" \
        --spot-paths "$CONDENSED/binance_spot_execution_stream_*.jsonl" \
        --out "$ART/binance_samevenue_forward/live_status.json" >/tmp/binance_samevenue_live_replay_latest.json
    fi
  fi
  sleep 300
done
