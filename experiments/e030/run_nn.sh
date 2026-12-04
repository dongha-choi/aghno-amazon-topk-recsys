#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e030/logs
for q in train store; do for s in 101 102; do
  python experiments/e030_eval.py nn --split $s --qmode $q > $L/nn_${q}_s$s.txt 2>&1 || echo "FAIL nn $q $s" >> $L/nn_fail.txt
done; done
echo DONE > $L/nn_done.txt
