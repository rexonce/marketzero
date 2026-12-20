#!/bin/bash
# Freeze the next immutable same-venue carry decision shortly before each funding boundary.
set -u
WORKDIR=/home/ubuntu/repos/marketzero-impact-premium
ART=/home/ubuntu/repos/marketzero/artifacts
exec 8>/tmp/binance_samevenue_forward_freeze.lock
flock -n 8 || exit 0
while true; do
  mins=$(python - <<'PY'
from datetime import datetime,timezone,timedelta
now=datetime.now(timezone.utc)
day=now.replace(hour=0,minute=0,second=0,microsecond=0)
bounds=[day+timedelta(hours=h) for h in (0,8,16)]
bounds += [day+timedelta(days=1)]
nxt=min(x for x in bounds if x>now)
print((nxt-now).total_seconds()/60)
PY
)
  boundary_iso=$(python - <<'PY'
from datetime import datetime,timezone,timedelta
now=datetime.now(timezone.utc)
day=now.replace(hour=0,minute=0,second=0,microsecond=0)
bounds=[day+timedelta(hours=h) for h in (0,8,16)] + [day+timedelta(days=1)]
print(min(x for x in bounds if x>now).replace(tzinfo=None).isoformat())
PY
)
  if awk -v m="$mins" 'BEGIN{exit !(m<=45)}' && ! grep -F "\"decision_boundary\":\"$boundary_iso\"" "$ART/binance_samevenue_forward/decisions.jsonl" >/dev/null 2>&1; then
    (
      cd "$WORKDIR" && python scripts/freeze_binance_funding_forecast_shadow.py         --artifact-root "$ART"         --decisions "$ART/binance_samevenue_forward/decisions.jsonl"         --universe "$ART/binance_carry_universe.json"         --boundary "$boundary_iso"         >>/tmp/marketzero_samevenue_forward_freeze.log 2>&1
    )
  fi
  sleep 300 8>&-
done
