#!/bin/bash
# waits (max 60 min) for the NN rep2 baseline queue PID, then NN pn + sim rep 1/2 on s101/s102
cd "$(dirname "$0")/../.."
P=$(cat experiments/e063/logs/queue_nn.pid)
for i in $(seq 1 120); do kill -0 $P 2>/dev/null || break; sleep 30; done
for s in 101 102; do for r in 1 2; do
  echo "$(date +%T) start nnsim s$s r$r"
  timeout 90m .venv/bin/python experiments/e030_eval.py nn --split $s --rep $r --plusnest --sim --tag _pnsim > experiments/e063/logs/nn_pnsim_s${s}_r${r}.txt 2>&1
  echo "$(date +%T) end nnsim s$s r$r rc=$?"
done; done
