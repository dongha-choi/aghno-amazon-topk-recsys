#!/bin/bash
cd "$(dirname "$0")/../.."
for s in 101 102; do for r in 1 2; do
  echo "$(date +%T) start din s$s r$r"
  timeout 2h .venv/bin/python experiments/e064_din.py --split $s --rep $r --sim --n-models 2 --epochs 6 > experiments/e064/logs/dinsim_s${s}_r${r}.txt 2>&1
  echo "$(date +%T) end din s$s r$r rc=$?"
done; done
