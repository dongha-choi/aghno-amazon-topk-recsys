#!/bin/bash
# E082 time-aware DIN2-nb3 V2 (2 splits x 2 reps, 2 nets each). Starts after E080 final (PID 1123). STOP file = skip rest.
cd "$(dirname "$0")/../.."
while kill -0 1123 2>/dev/null; do sleep 30; done
for sr in "101 1" "102 1" "101 2" "102 2"; do set -- $sr
  [ -f experiments/e082/STOP ] && break
  .venv/bin/python experiments/e064_din.py --split $1 --rep $2 --sim --arch din2 --lcap 32 --nb 3 --time --n-models 2 --epochs 6 --tag e070 > experiments/e082/v2_s$1_r$2.txt 2>&1
done
echo done > experiments/e082/done.txt
