#!/bin/bash
set -u
while true; do
  python /home/ubuntu/direxion_holdings_capture.py >>/tmp/direxion_holdings_capture.log 2>>/tmp/direxion_holdings_capture.err
  sleep 21600
done
