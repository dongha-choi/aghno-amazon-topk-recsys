#!/bin/bash
# E083 item-side consumer attention (W=8 per side) on DIN2-nb3, V2 2x2; then the remaining E081 ablations (bge, clip, sim).
cd "$(dirname "$0")/../.."
while kill -0 3401 2>/dev/null; do sleep 20; done
for sr in "101 1" "102 1" "101 2" "102 2"; do set -- $sr
  [ -f experiments/e083/STOP ] && break
  .venv/bin/python experiments/e064_din.py --split $1 --rep $2 --sim --arch din2 --lcap 32 --nb 3 --cons 8 --n-models 2 --epochs 6 --tag e070 > experiments/e083/v2_s$1_r$2.txt 2>&1
done
echo done > experiments/e083/done.txt
for d in bge clip; do
  .venv/bin/python experiments/e064_din.py --split 101 --rep 1 --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --tag e070 --drop $d > experiments/e081/abl_$d.txt 2>&1
done
.venv/bin/python experiments/e064_din.py --split 101 --rep 1 --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --tag e070 > experiments/e081/abl_sim.txt 2>&1
echo done > experiments/e081/done.txt
