#!/bin/bash
set -u
while true; do
  python /home/ubuntu/proshares_holdings_capture.py >>/tmp/proshares_holdings_capture.log 2>>/tmp/proshares_holdings_capture.err
  sleep 21600
done
