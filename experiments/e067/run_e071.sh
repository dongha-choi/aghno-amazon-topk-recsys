#!/bin/bash
cd /home/carma/kaggle/amazon-topk
for s in 101 102; do for r in 1 2; do
  .venv/bin/python experiments/e064_din.py --split $s --rep $r --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --tag e070 > experiments/e067/logs/e071_s${s}_r${r}.txt 2>&1
done; done
echo done > experiments/e067/logs/e071_done.txt
