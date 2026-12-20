#!/bin/bash
# Restart research-only MarketZero data/paper daemons after VM sleep or process exit.
set -u

ensure() {
  pattern="$1"; workdir="$2"; log="$3"; shift 3
  if ! pgrep -f "$pattern" >/dev/null 2>&1; then
    mkdir -p "$(dirname "$log")"
    (cd "$workdir" && setsid --fork python "$@" >>"$log" 2>&1 </dev/null & disown)
  fi
}

MZ=/home/ubuntu/repos/marketzero
DEEP=/home/ubuntu/repos/marketzero-deep-orderflow
MARKPRICE=/home/ubuntu/repos/marketzero-markprice
XVENUE=/home/ubuntu/repos/marketzero-crossvenue-basis
MARGIN=/home/ubuntu/repos/marketzero-margin-spec
SPOT=/home/ubuntu/repos/marketzero-spot-execution
CONFIG=/home/ubuntu/repos/marketzero/configs/super_crypto_4h.yaml

ensure '^python scripts/crowding_paper.py' "$MZ" /tmp/marketzero_crowding.log scripts/crowding_paper.py --config configs/super_crypto_4h.yaml --out-dir artifacts/crowding_paper --loop --sleep-secs 180
ensure '^python scripts/funding_carry_paper.py' "$MZ" /tmp/marketzero_funding.log scripts/funding_carry_paper.py --config configs/super_crypto_4h.yaml --out-dir artifacts/funding_carry_paper --loop --sleep-secs 180
ensure '^python scripts/equity_funding_paper.py' "$MZ" /tmp/marketzero_equity_funding.log scripts/equity_funding_paper.py --config configs/super_crypto_4h.yaml --out-dir artifacts/equity_funding_paper --loop --sleep-secs 300
ensure '^python scripts/xstock_basis_paper.py' "$MZ" /tmp/marketzero_xstock_basis.log scripts/xstock_basis_paper.py --config configs/super_crypto_4h.yaml --out-dir artifacts/xstock_basis_paper --loop --sleep-secs 300
ensure '^python scripts/binance_hl_carry_paper.py' "$MZ" /tmp/marketzero_binance_hl_carry.log scripts/binance_hl_carry_paper.py --config "$CONFIG" --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_hl_carry_paper --loop --sleep-secs 180

ensure '^python scripts/okx_metrics_recorder.py' "$MZ" /tmp/marketzero_okx_metrics.log scripts/okx_metrics_recorder.py --out artifacts/okx_metrics_5m.jsonl --interval-secs 300 --pause-secs .25
ensure '^python scripts/corporate_action_recorder.py' "$MZ" /tmp/marketzero_okx_ca.log scripts/corporate_action_recorder.py --out artifacts/okx_corporate_actions_forward.jsonl --interval-secs 900
ensure '^python scripts/binance_corporate_action_recorder.py' "$MZ" /tmp/marketzero_binance_ca.log scripts/binance_corporate_action_recorder.py --out artifacts/binance_corporate_actions_forward.jsonl --interval-secs 900
ensure '^python scripts/binance_equity_metrics_recorder.py' "$MZ" /tmp/marketzero_binance_equity_metrics.log scripts/binance_equity_metrics_recorder.py --out artifacts/binance_equity_metrics_5m.jsonl --interval-secs 300

if [ -f "$MZ/artifacts/okx_top100_symbols.txt" ]; then
  TOP100_SYMBOLS=$(tr -d '\n' < "$MZ/artifacts/okx_top100_symbols.txt")
  ensure '^python scripts/okx_metrics_recorder.py --symbols BTCUSDT' "$MZ" /tmp/marketzero_okx_top100.log scripts/okx_metrics_recorder.py --symbols "$TOP100_SYMBOLS" --out artifacts/okx_metrics_top100_15m.jsonl --interval-secs 900 --pause-secs .12
fi
if [ -f "$MZ/artifacts/okx_equity_commodity_symbols.txt" ]; then
  EQUITY_SYMBOLS=$(tr -d '\n' < "$MZ/artifacts/okx_equity_commodity_symbols.txt")
  ensure '^python scripts/okx_metrics_recorder.py --symbols AAOIUSDT' "$MZ" /tmp/marketzero_okx_equity_metrics.log scripts/okx_metrics_recorder.py --symbols "$EQUITY_SYMBOLS" --out artifacts/okx_equity_commodity_metrics_1h.jsonl --interval-secs 3600 --pause-secs .08
fi
ensure '^python scripts/corporate_action_candle_recorder.py' "$MZ" /tmp/marketzero_ca_candles.log scripts/corporate_action_candle_recorder.py --interval-secs 900

ensure '^python scripts/xstock_liquidity_recorder.py' "$MZ" /tmp/marketzero_xstock_liquidity.log scripts/xstock_liquidity_recorder.py --out artifacts/xstock_liquidity_5m.jsonl --interval-secs 300
ensure '^python scripts/binance_hl_liquidity_recorder.py' "$MZ" /tmp/marketzero_binance_hl_liquidity.log scripts/binance_hl_liquidity_recorder.py --out artifacts/binance_hl_liquidity_5m.jsonl --interval-secs 300
ensure '^python scripts/crossvenue_perp_recorder.py' "$XVENUE" /tmp/marketzero_crossvenue.log scripts/crossvenue_perp_recorder.py --out /home/ubuntu/repos/marketzero/artifacts/crossvenue_perp_metrics_5m.jsonl --interval-secs 300
ensure '^python scripts/hyperliquid_xyz_metrics_recorder.py' "$XVENUE" /tmp/marketzero_hl_xyz_metrics.log scripts/hyperliquid_xyz_metrics_recorder.py --out /home/ubuntu/repos/marketzero/artifacts/hyperliquid_xyz_metrics_1m.jsonl --interval-secs 60
ensure '^python scripts/binance_hl_liquidity_recorder.py --symbols AVGO' "$XVENUE" /tmp/marketzero_avgo_liquidity.log scripts/binance_hl_liquidity_recorder.py --symbols AVGO --target-notionals 500,1000,2500,5000 --out /home/ubuntu/repos/marketzero/artifacts/binance_hl_avgo_liquidity_1m.jsonl --interval-secs 60

ensure '^python scripts/binance_execution_stream_recorder.py AMDUSDT' "$MARKPRICE" /tmp/marketzero_execution_stream.log scripts/binance_execution_stream_recorder.py AMDUSDT AVGOUSDT CRCLUSDT CRMUSDT EWYUSDT GOOGLUSDT INTCUSDT LITEUSDT MRVLUSDT MSTRUSDT MUUSDT NVDAUSDT QQQUSDT SKHYUSDT SNDKUSDT SOXLUSDT SOXSUSDT SPCXUSDT SPYUSDT TSLAUSDT MUUUSDT MVLLUSDT INTWUSDT SKUUUSDT SKDDUSDT AGPUUSDT DRAMUSDT SNXXUSDT KORUUSDT TQQQUSDT SQQQUSDT TMFUSDT UVXYUSDT --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_stream --quote-interval-secs 1 --mark-price
ensure '^python scripts/binance_execution_stream_recorder.py NVDAUSDT MUUSDT' "$DEEP" /tmp/marketzero_depth_stream.log scripts/binance_execution_stream_recorder.py NVDAUSDT MUUSDT AMDUSDT TSLAUSDT SNDKUSDT CRCLUSDT CRMUSDT SPYUSDT EWYUSDT GOOGLUSDT INTCUSDT MRVLUSDT KORUUSDT MUUUSDT QQQUSDT SKHYUSDT SOXLUSDT SOXSUSDT SQQQUSDT TMFUSDT TQQQUSDT UVXYUSDT INTWUSDT MVLLUSDT SKUUUSDT SKDDUSDT SNXXUSDT --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream --quote-interval-secs 1 --depth-levels 20 --depth-update-ms 500

ensure '^python scripts/binance_spot_execution_recorder.py .*--out-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream' "$SPOT" /tmp/marketzero_spot_execution.log scripts/binance_spot_execution_recorder.py --depth-symbols AMD,AVGO,CRCL,EWY,GOOGL,INTC,MRVL,MU,MSTR,NBIS,NVDA,QQQ,SMH,VST,STX,SNDK,SOXL,SPCX,TSLA,MUU,MVLL,INTW,SKUU,SKDD,AGPU,DRAM,SNXX,KORU,TQQQ,SQQQ,TMF,UVXY,SOXS --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream --quote-interval-secs 1 --depth-interval-secs 30 --trade-interval-secs 10
ensure '^python scripts/binance_spot_race_stream_recorder.py' "$SPOT" /tmp/marketzero_spot_race_stream.log scripts/binance_spot_race_stream_recorder.py MUU CRM SPY TQQQ SQQQ SOXL SOXS TMF KORU UVXY INTW MVLL SKUU SKDD SNXX AGPU DRAM AVGO EWY QQQ SMH VST STX --out-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_race_stream --depth-levels 5 --depth-update-ms 100

# Point-in-time Nasdaq dividend-calendar capture for forward corporate-action shadows.
if ! pgrep -f nasdaq_dividend_calendar_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/nasdaq_dividend_calendar_loop.sh >/tmp/marketzero_nasdaq_calendar_loop.log 2>&1 < /dev/null &
fi

# Official issuer holdings snapshots used to validate leveraged-ETF financing and reset economics.
if ! pgrep -f '[p]roshares_holdings_loop.sh' >/dev/null 2>&1; then
  setsid /home/ubuntu/proshares_holdings_loop.sh >/tmp/proshares_holdings_loop.log 2>&1 < /dev/null &
fi
if ! pgrep -f '[d]irexion_holdings_loop.sh' >/dev/null 2>&1; then
  setsid /home/ubuntu/direxion_holdings_loop.sh >/tmp/direxion_holdings_loop.log 2>&1 < /dev/null &
fi

# Point-in-time issuer/public distribution amount capture for leveraged ETFs.
ensure '^python scripts/leveraged_distribution_event_recorder.py' "$XVENUE" /tmp/marketzero_distribution_events.log scripts/leveraged_distribution_event_recorder.py --out /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_event_calendar.jsonl --interval-secs 300 --loop
ensure '^python scripts/tradr_distribution_notice_recorder.py' "$XVENUE" /tmp/marketzero_tradr_notice.log scripts/tradr_distribution_notice_recorder.py --out /home/ubuntu/repos/marketzero/artifacts/tradr_distribution_notice_snapshots.jsonl --interval-secs 300 --loop
ensure '^python scripts/capture_adgm_bstock_disclosures.py' "$XVENUE" /tmp/marketzero_adgm_disclosures.log scripts/capture_adgm_bstock_disclosures.py --out /home/ubuntu/repos/marketzero/artifacts/adgm_bstock_corporate_actions.jsonl --interval-secs 300 --loop
ensure '^python scripts/capture_adgm_bstock_outstanding.py' "$XVENUE" /tmp/marketzero_adgm_outstanding.log scripts/capture_adgm_bstock_outstanding.py --out /home/ubuntu/repos/marketzero/artifacts/adgm_bstock_outstanding_certificates.jsonl --interval-secs 3600 --loop

# Immutable leveraged-distribution shadow freezer driven by point-in-time calendar captures.
if ! pgrep -f leveraged_distribution_freeze_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/leveraged_distribution_freeze_loop.sh >/tmp/marketzero_leveraged_freeze_loop.log 2>&1 < /dev/null &
fi

# Replay immutable leveraged-distribution shadows against synchronized quote/funding/multiplier tapes.
if ! pgrep -f leveraged_distribution_replay_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/leveraged_distribution_replay_loop.sh >/tmp/marketzero_leveraged_replay_loop.log 2>&1 < /dev/null &
fi

# Freeze immutable leveraged-distribution policy decisions at their fixed pre-event times.
if ! pgrep -f leveraged_distribution_decision_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/leveraged_distribution_decision_loop.sh >/tmp/marketzero_leveraged_decision_loop.log 2>&1 < /dev/null &
fi

# Replay entered leveraged-distribution policy decisions after their fixed exits.
if ! pgrep -f leveraged_distribution_decision_replay_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/leveraged_distribution_decision_replay_loop.sh >/tmp/marketzero_leveraged_decision_replay_loop.log 2>&1 < /dev/null &
fi

# Realized Hyperliquid funding tape for dividend/carry replay; append-only duplicates are deduped downstream.
if ! pgrep -f hyperliquid_funding_priority_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/hyperliquid_funding_priority_loop.sh >/tmp/marketzero_hl_funding_priority_loop.log 2>&1 < /dev/null &
fi

# Public on-chain ERC-8056 multiplier tape for exact bStock corporate-action evidence.
if ! pgrep -f bstock_multiplier_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/bstock_multiplier_loop.sh >/tmp/marketzero_bstock_multiplier_loop.log 2>&1 < /dev/null &
fi


# Condensed live same-venue forward replay for immutable funding/basis carry decisions.
if ! pgrep -f binance_samevenue_live_replay_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_samevenue_live_replay_loop.sh >/tmp/marketzero_samevenue_live_replay_loop.log 2>&1 < /dev/null &
fi


# Public daily archive updater for causal weekly funding/liquidity features.
if ! pgrep -f binance_archive_update_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_archive_update_loop.sh >/tmp/marketzero_binance_archive_loop.log 2>&1 < /dev/null &
fi

# Immutable same-venue forward decision freezer near funding boundaries.
if ! pgrep -f binance_samevenue_forward_freeze_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_samevenue_forward_freeze_loop.sh >/tmp/marketzero_samevenue_forward_freeze_loop.log 2>&1 < /dev/null &
fi

# Public leverage-bracket snapshots drive exact impact-margin-notional reconstruction.
if ! pgrep -f '[b]inance_leverage_bracket_loop.sh' >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_leverage_bracket_loop.sh >/tmp/binance_leverage_bracket_loop.log 2>&1 < /dev/null &
fi

# Research-only impact-premium funding forecast freezer.
if ! pgrep -f impact_funding_forecast_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/impact_funding_forecast_loop.sh >/tmp/marketzero_impact_forecast_loop.log 2>&1 < /dev/null &
fi


# Low-cost causal impact-premium minute bars and their immutable horizon forecasts.
if ! pgrep -f '^python scripts/impact_premium_tailer.py' >/dev/null 2>&1; then
  (cd "$XVENUE" && setsid --fork python scripts/impact_premium_tailer.py >>/tmp/impact_premium_tailer.log 2>&1 </dev/null & disown)
fi
if ! pgrep -f '^python scripts/impact_premium_forecast_tailer.py' >/dev/null 2>&1; then
  (cd "$XVENUE" && setsid --fork python scripts/impact_premium_forecast_tailer.py >>/tmp/impact_premium_forecast_tailer.log 2>&1 </dev/null & disown)
fi

# Post-settlement impact-premium forecast evaluator.
if ! pgrep -f binance_impact_forecast_eval_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_impact_forecast_eval_loop.sh >/tmp/marketzero_impact_forecast_eval_loop.log 2>&1 < /dev/null &
fi


# Condensed leveraged-perp quote/mark tape so distribution replay does not rescan irrelevant trade noise.
if ! pgrep -f binance_leveraged_condense_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_leveraged_condense_loop.sh >/tmp/marketzero_leveraged_condense_loop.log 2>&1 < /dev/null &
fi

if ! pgrep -f binance_leveraged_metrics_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/binance_leveraged_metrics_loop.sh >/tmp/marketzero_leveraged_metrics_loop.log 2>&1 < /dev/null &
fi

# Compress inactive high-frequency tapes so event capture can survive through the December replay window.
if ! pgrep -f marketzero_compress_artifacts_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/marketzero_compress_artifacts_loop.sh >/tmp/marketzero_compress_artifacts_loop.log 2>&1 < /dev/null &
fi

# Higher-resolution multiplier tape for imminent/event-critical symbols.
if ! pgrep -f bstock_multiplier_priority_loop.sh >/dev/null 2>&1; then
  setsid /home/ubuntu/bstock_multiplier_priority_loop.sh >/tmp/marketzero_bstock_multiplier_priority_loop.log 2>&1 < /dev/null &
fi
# Binance public RWA bStock list/dynamic recorder
if ! pgrep -f 'bstock_rwa_public_loop.sh' >/dev/null; then
  nohup /home/ubuntu/bstock_rwa_public_loop.sh >/tmp/marketzero_bstock_rwa_public_loop.log 2>&1 &
fi
# Binance public RWA/CEX basis analyzer
if ! pgrep -f 'bstock_rwa_basis_loop.sh' >/dev/null; then
  nohup /home/ubuntu/bstock_rwa_basis_loop.sh >/tmp/marketzero_bstock_rwa_basis_loop.log 2>&1 &
fi
# High-frequency public RWA recorder for the MUU event window
if ! pgrep -f 'bstock_rwa_event_priority_loop.sh' >/dev/null; then
  nohup /home/ubuntu/bstock_rwa_event_priority_loop.sh >/tmp/marketzero_bstock_rwa_event_loop.log 2>&1 &
fi
# Public-chain transfer/mint watcher for delayed corporate-action supply analysis
if ! pgrep -f 'bstock_transfer_watch_loop.sh' >/dev/null; then
  nohup /home/ubuntu/bstock_transfer_watch_loop.sh >/tmp/marketzero_bstock_transfer_loop.log 2>&1 &
fi

# Repeated public-notice scan for delayed record/activation corporate-action seams
if ! pgrep -f 'bstock_activation_seam_loop.sh' >/dev/null; then
  nohup /home/ubuntu/bstock_activation_seam_loop.sh >/tmp/marketzero_bstock_activation_seam_loop.log 2>&1 &
fi

# External public venue quotes for cross-venue corporate-action seam evidence
if ! pgrep -f 'external_bstock_venue_loop.sh' >/dev/null; then
  nohup /home/ubuntu/external_bstock_venue_loop.sh >/tmp/marketzero_external_bstock_venue_loop.log 2>&1 &
fi

# Public-chain supply ownership split for delayed-corporate-action evidence
if ! pgrep -f 'bstock_supply_breakdown_loop.sh' >/dev/null; then
  nohup /home/ubuntu/bstock_supply_breakdown_loop.sh >/tmp/marketzero_bstock_supply_breakdown_loop.log 2>&1 &
fi

# Public-chain exact multiplier precommitment watcher for corporate-action evidence
if ! pgrep -f 'bstock_multiplier_watch.py' >/dev/null; then
  nohup python /home/ubuntu/bstock_multiplier_watch.py >/tmp/marketzero_bstock_multiplier_watch.log 2>&1 &
fi

# All-bStock exact multiplier precommitment scanner for future corporate-action seams.
ensure '^python scripts/scan_bstock_multiplier_precommitments.py' "$XVENUE" /tmp/marketzero_bstock_precommitments.log scripts/scan_bstock_multiplier_precommitments.py --interval-secs 60


# MUU indexed-holder surveillance (pre-distribution event)
if ! pgrep -f "muu_holder_snapshot_loop.sh" >/dev/null; then
  nohup /home/ubuntu/muu_holder_snapshot_loop.sh >> /tmp/marketzero_muu_holder_snapshot_loop.log 2>&1 &
fi

# High-frequency leveraged-bStock spot depth for post-snapshot race validation.
if ! pgrep -f '^python scripts/binance_spot_execution_recorder.py .*binance_spot_leveraged_depth1s' >/dev/null; then
  nohup /home/ubuntu/bstock_leveraged_depth1s_loop.sh >>/tmp/marketzero_spot_leveraged_depth1s.log 2>&1 &
fi

# Low-latency exact precommitment scanner and exact-trigger paper freezer.
# Retire only legacy v1 feed consumers before starting the v2 feed; otherwise a VM
# migration can run duplicate monitors that both write the same paper-entry log.
legacy_precommitment_path='bstock_multiplier_precommitment_watch_unconfirmed\.jsonl'
pkill -f "scan_bstock_multiplier_precommitments.py .*${legacy_precommitment_path}" 2>/dev/null || true
pkill -f "watch_bstock_multiplier_websocket.py .*${legacy_precommitment_path}" 2>/dev/null || true
pkill -f "exact_triggered_snapshot_race_monitor.py .*${legacy_precommitment_path}" 2>/dev/null || true
if ! pgrep -f '^python scripts/scan_bstock_multiplier_precommitments.py .*bstock_multiplier_precommitment_watch_unconfirmed_v2.jsonl' >/dev/null; then
  (cd "$XVENUE" && setsid --fork python scripts/scan_bstock_multiplier_precommitments.py --interval-secs 10 --confirmation-blocks 0 --out /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_precommitment_watch_unconfirmed_v2.jsonl >>/tmp/bstock_precommit_unconfirmed.out 2>>/tmp/bstock_precommit_unconfirmed.err </dev/null & disown)
fi
if ! pgrep -f '^python scripts/watch_bstock_multiplier_websocket.py .*bstock_multiplier_precommitment_watch_unconfirmed_v2.jsonl' >/dev/null; then
  (cd "$XVENUE" && setsid --fork python scripts/watch_bstock_multiplier_websocket.py --out /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_precommitment_watch_unconfirmed_v2.jsonl >>/tmp/bstock_precommit_websocket.out 2>>/tmp/bstock_precommit_websocket.err </dev/null & disown)
fi
if ! pgrep -f '^python scripts/exact_triggered_snapshot_race_monitor.py .*bstock_multiplier_precommitment_watch_unconfirmed_v2.jsonl' >/dev/null; then
  (cd "$SPOT" && setsid --fork python scripts/exact_triggered_snapshot_race_monitor.py --precommitment-path /home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_precommitment_watch_unconfirmed_v2.jsonl --spot-race-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s --futures-depth-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream --futures-mark-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_stream --out /home/ubuntu/repos/marketzero/artifacts/bstock_exact_triggered_snapshot_race_entries.jsonl --interval-secs 0.5 >>/tmp/exact_trigger_monitor.out 2>>/tmp/exact_trigger_monitor.err </dev/null & disown)
fi

# Exact-trigger paper-entry evaluator for matured forward events.
if ! pgrep -f '^python scripts/exact_triggered_snapshot_race_evaluation_loop.py --entries /home/ubuntu/repos/marketzero/artifacts/bstock_exact_triggered_snapshot_race_entries.jsonl' >/dev/null; then
  (cd "$SPOT" && nohup python scripts/exact_triggered_snapshot_race_evaluation_loop.py --entries /home/ubuntu/repos/marketzero/artifacts/bstock_exact_triggered_snapshot_race_entries.jsonl --evaluations /home/ubuntu/repos/marketzero/artifacts/bstock_snapshot_race_forward_evaluations.jsonl --spot-race-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s --futures-depth-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream --interval-secs 30 >>/tmp/exact_trigger_evaluator.out 2>>/tmp/exact_trigger_evaluator.err </dev/null & disown)
fi

# Issuer exact-amount trigger monitor and evaluator for leveraged-distribution paper entries.
if ! pgrep -f '^python scripts/issuer_amount_triggered_snapshot_race_monitor.py' >/dev/null; then
  (cd "$SPOT" && nohup python scripts/issuer_amount_triggered_snapshot_race_monitor.py --calendar-path /home/ubuntu/repos/marketzero/artifacts/leveraged_distribution_event_calendar.jsonl --spot-race-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s --futures-depth-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream --futures-mark-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_stream --out /home/ubuntu/repos/marketzero/artifacts/bstock_issuer_amount_triggered_snapshot_race_entries.jsonl --min-ex-date 2026-12-17 --interval-secs 1 >>/tmp/issuer_amount_trigger_monitor.out 2>>/tmp/issuer_amount_trigger_monitor.err </dev/null & disown)
fi
if ! pgrep -f '^python scripts/exact_triggered_snapshot_race_evaluation_loop.py --entries /home/ubuntu/repos/marketzero/artifacts/bstock_issuer_amount_triggered_snapshot_race_entries.jsonl' >/dev/null; then
  (cd "$SPOT" && nohup python scripts/exact_triggered_snapshot_race_evaluation_loop.py --entries /home/ubuntu/repos/marketzero/artifacts/bstock_issuer_amount_triggered_snapshot_race_entries.jsonl --evaluations /home/ubuntu/repos/marketzero/artifacts/bstock_snapshot_race_forward_evaluations.jsonl --spot-race-dir /home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s --futures-depth-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream --interval-secs 30 >>/tmp/issuer_amount_trigger_evaluator.out 2>>/tmp/issuer_amount_trigger_evaluator.err </dev/null & disown)
fi

if ! pgrep -f '^python scripts/leveraged_decay_perp_paper.py monitor' >/dev/null; then
  (cd "$XVENUE" && nohup python scripts/leveraged_decay_perp_paper.py monitor --depth-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream --mark-dir /home/ubuntu/repos/marketzero/artifacts/binance_execution_stream --freeze-out /home/ubuntu/repos/marketzero/artifacts/leveraged_decay_perp_forward_freeze.jsonl --events-out /home/ubuntu/repos/marketzero/artifacts/leveraged_decay_perp_forward_events.jsonl --interval-secs 60 >>/tmp/leveraged_decay_paper.out 2>>/tmp/leveraged_decay_paper.err </dev/null & disown)
fi

# Forward leveraged-decay evaluators and rolling funding forecast capture.
if ! pgrep -f 'spot_decay_shadow_loop.sh' >/dev/null; then
  nohup bash /home/ubuntu/spot_decay_shadow_loop.sh >/tmp/spot_decay_shadow_loop.out 2>&1 &
fi
if ! pgrep -f 'paired_decay_shadow_loop.sh' >/dev/null; then
  nohup bash /home/ubuntu/paired_decay_shadow_loop.sh >/tmp/paired_decay_shadow_loop.out 2>&1 &
fi
if ! pgrep -f 'paired_alt_arms_loop.sh' >/dev/null; then
  nohup bash /home/ubuntu/paired_alt_arms_loop.sh >/tmp/paired_alt_arms_loop.out 2>&1 &
fi
if ! pgrep -f 'funding_rate_forecast_loop.sh' >/dev/null; then
  nohup bash /home/ubuntu/funding_rate_forecast_loop.sh >/tmp/funding_rate_forecast_loop.out 2>&1 &
fi
if ! pgrep -f 'generic_funding_event_tailer.py' >/dev/null; then
  cd /home/ubuntu/repos/marketzero-crossvenue-basis && nohup python scripts/generic_funding_event_tailer.py >/tmp/generic_funding_tailer.log 2>&1 &
fi
if ! pgrep -f 'residual_hedged_decay_loop.sh' >/dev/null; then
  nohup bash /home/ubuntu/residual_hedged_decay_loop.sh >/tmp/residual_hedged_loop.out 2>&1 &
fi
