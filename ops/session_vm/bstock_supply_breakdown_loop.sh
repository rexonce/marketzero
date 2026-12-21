#!/usr/bin/env bash
cd /home/ubuntu/repos/marketzero-crossvenue-basis || exit 1
while true; do
  python scripts/bstock_supply_breakdown_recorder.py \
    --symbol MUU \
    --contract 0x0bb3fa77e0809f42948e435f04883c25415e8263 \
    --address hotwallet=0x52854a35cf896a57b3a861ba7fbd2171f2445ef2 \
    --address minting=0x5948602680fe4aea08d98302337a2715b3aadad1 \
    --address redemption=0xc94e485510c458860f89d23dcb8dd34bd10e6b8b \
    --address issuer_operator=0xa42436335a41fa6c82cde224ae2b82c025027e5b \
    --address admin=0x45e35fe982f3869221b222abea372fa97aa7679d \
    --address binance_cold28=0x5a52e96bacdabb82fd05763e25335261b270efcb \
    --address binance_deposit_ceffu=0xed9b63d1d4efa9ae415854486400c9354227bcdd \
    --address bstock_custody_proxy=0xe2588c219697f520757b82f5b0119d72bddc0e13 \
    --address binance138=0x1d40c7717b8c43f877644ba86ec353bdc35c03dc \
    --out /home/ubuntu/repos/marketzero/artifacts/bstock_supply_breakdown.jsonl \
    --loop --interval-secs 30 --timeout-secs 8 \
    >>/tmp/marketzero_bstock_supply_breakdown.log 2>&1
  sleep 5
done
