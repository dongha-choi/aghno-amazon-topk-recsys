#!/bin/bash
cd /home/carma/kaggle/amazon-topk
for s in 101 102; do for r in 1 2; do
  .venv/bin/python experiments/e064_din.py --split $s --rep $r --sim --arch din2 --spec --lcap 64 --n-models 2 --epochs 10 --tag e067 > experiments/e067/logs/v2_s${s}_r${r}.txt 2>&1
done; done
echo done > experiments/e067/logs/v2_done.txt
