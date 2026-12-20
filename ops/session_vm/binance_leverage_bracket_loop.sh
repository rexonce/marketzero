#!/bin/bash
# Append public leverage-bracket snapshots whenever contract IMN parameters change.
set -u
while true; do
  python /home/ubuntu/record_binance_leverage_brackets.py >>/tmp/binance_leverage_brackets.log 2>>/tmp/binance_leverage_brackets.err
  sleep 3600
done
