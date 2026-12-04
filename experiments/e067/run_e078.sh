#!/bin/bash
# usage: run_e078.sh <tag> <hp> [<tag> <hp> ...]  (s101 r1, r2 for each)
cd /home/carma/kaggle/amazon-topk
while [ $# -ge 2 ]; do
  for r in 1 2; do
    .venv/bin/python experiments/e064_din.py --split 101 --rep $r --sim --arch din2 --lcap 32 --nb 3 --hp "$2" --n-models 2 --epochs 6 --tag $1 > experiments/e067/logs/$1_s101_r${r}.txt 2>&1
  done
  echo done > experiments/e067/logs/$1_done.txt
  shift 2
done
