#!/bin/bash
# E089 DIN2-nb3 + time + kp V2 (2 reps of one split). usage: run89.sh <split>
cd "$(dirname "$0")/../.."
mkdir -p experiments/e089
for r in 1 2; do
  [ -f experiments/e089/STOP ] && break
  .venv/bin/python experiments/e064_din.py --split $1 --rep $r --sim --arch din2 --lcap 32 --nb 3 --time --kp --n-models 2 --epochs 6 --tag e070 > experiments/e089/v2_s$1_r$r.txt 2>&1
done
echo done > experiments/e089/done_s$1.txt
