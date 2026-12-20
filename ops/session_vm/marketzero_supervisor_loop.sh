#!/bin/bash
while true; do
  /home/ubuntu/marketzero_supervisor.sh >/tmp/marketzero_supervisor_loop_pass.log 2>&1
  sleep 30
done
