#!/bin/bash
# E088 DIN2-nb3 + kernel pooling of raw cosines V2. usage: run.sh <split> <wait_pid or 0>
cd "$(dirname "$0")/../.."
if [ "$2" != "0" ]; then while kill -0 $2 2>/dev/null; do sleep 20; done; fi
for r in 1 2; do
  [ -f experiments/e088/STOP ] && break
  .venv/bin/python experiments/e064_din.py --split $1 --rep $r --sim --arch din2 --lcap 32 --nb 3 --kp --n-models 2 --epochs 6 --tag e070 > experiments/e088/v2_s$1_r$r.txt 2>&1
done
echo done > experiments/e088/done_s$1.txt
