#!/bin/bash
# E081: DIN2-nb3 input-block ablation, s101 rep1 (single seed, diagnostic). Baseline = dine070sim_nb3_s101_r1.
cd "$(dirname "$0")/../.."
for d in ials bge clip; do
  .venv/bin/python experiments/e064_din.py --split 101 --rep 1 --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --tag e070 --drop $d > experiments/e081/abl_$d.txt 2>&1
done
# sim-feature ablation (no --sim; 55 row features)
.venv/bin/python experiments/e064_din.py --split 101 --rep 1 --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --tag e070 > experiments/e081/abl_sim.txt 2>&1
echo done > experiments/e081/done.txt
