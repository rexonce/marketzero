#!/bin/bash
# Daily public Binance archive updater; probes one liquid symbol before fanning out.
set -u
WORKDIR=/home/ubuntu/repos/marketzero-impact-premium
ART=/home/ubuntu/repos/marketzero/artifacts
STATE=/tmp/binance_archive_update_done
mkdir -p /tmp
while true; do
  yesterday=$(date -u -d 'yesterday' +%F)
  probe="https://data.binance.vision/data/futures/um/daily/premiumIndexKlines/NVDAUSDT/1m/NVDAUSDT-1m-${yesterday}.zip"
  code=$(python - "$probe" <<'PY'
import sys,requests
try:
 print(requests.head(sys.argv[1],timeout=10).status_code)
except Exception:
 print('000')
PY
)
  if [ "$code" = "200" ] && [ "$(cat "$STATE" 2>/dev/null)" != "$yesterday" ]; then
    echo "$(date -u -Is) updating archives for $yesterday" >>/tmp/marketzero_binance_archive_update.log
    BASES=$(python -c "import json;u=json.load(open('/home/ubuntu/repos/marketzero/artifacts/binance_carry_universe.json'));print(','.join(u['overlap_symbols']))")
    SYMBOLS=$(python -c "import json;u=json.load(open('/home/ubuntu/repos/marketzero/artifacts/binance_carry_universe.json'));print(' '.join(s+'USDT' for s in u['overlap_symbols']))")
    start=$(date -u -d "$yesterday - 3 days" +%F)
    backfill_start="$yesterday"
    lastdone=$(cat "$STATE" 2>/dev/null || true)
    if [ -n "$lastdone" ]; then
      next_missing=$(date -u -d "$lastdone + 1 day" +%F 2>/dev/null || echo "$yesterday")
      if [[ "$next_missing" < "$yesterday" ]]; then
        backfill_start="$next_missing"
      fi
    fi
    (
      cd "$WORKDIR" &&
      python scripts/download_binance_equity_daily.py --out-dir "$ART/binance_equity_futures" --start "$backfill_start" --end "$yesterday" --symbols "$BASES" --workers 4 &&
      python scripts/download_binance_premium_index.py $SYMBOLS --start "$start" --end "$yesterday" --premium-dir "$ART/binance_premium_index" --funding-dir "$ART/binance_equity_funding_reconstructed" --workers 3 --us-equity-tradfi &&
      python scripts/download_binance_bstock_candles.py --out-dir "$ART/binance_bstock_candles" --start 2026-06-01 --symbols "$BASES" --workers 2
    ) >>/tmp/marketzero_binance_archive_update.log 2>&1 && echo "$yesterday" > "$STATE"
  fi
  sleep 1800
done
