#!/bin/bash
cd /home/carma/kaggle/amazon-topk
for r in 1 2; do
  .venv/bin/python experiments/e064_din.py --split 101 --rep $r --sim --arch din2 --lcap 32 --nb 3 --nest2 --n-models 2 --epochs 6 --tag e076 > experiments/e067/logs/e076_s101_r${r}.txt 2>&1
done
for i in $(seq 1 120); do [ -f experiments/e067/logs/build_n102b_done.txt ] && break; sleep 30; done
[ -d data/processed/cache/e063_sim_n102b ] || { echo "n102b missing" > experiments/e067/logs/e076_done.txt; exit 1; }
for r in 1 2; do
  .venv/bin/python experiments/e064_din.py --split 102 --rep $r --sim --arch din2 --lcap 32 --nb 3 --nest2 --n-models 2 --epochs 6 --tag e076 > experiments/e067/logs/e076_s102_r${r}.txt 2>&1
done
echo done > experiments/e067/logs/e076_done.txt
