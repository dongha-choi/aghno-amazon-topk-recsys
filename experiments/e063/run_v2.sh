#!/bin/bash
# E063 V2 queue: waits (max 90 min) for the baseline LGB PID, then LGB pnqw + sim, rep 1/2 on s101/s102.
cd "$(dirname "$0")/../.."
BASE=$(cat experiments/e062/logs/lgb_pnqw_s102_r2.pid)
for i in $(seq 1 180); do kill -0 $BASE 2>/dev/null || break; sleep 30; done
for s in 101 102; do for r in 1 2; do
  echo "$(date +%T) start s$s r$r"
  timeout 3h .venv/bin/python experiments/e030_eval.py lgb --cfg fix --split $s --rep $r --qweight --plusnest --sim --tag _pnqwsim \
    > experiments/e063/logs/lgb_pnqwsim_s${s}_r${r}.txt 2>&1
  echo "$(date +%T) end s$s r$r rc=$?"
done; done
