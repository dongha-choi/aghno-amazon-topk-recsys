#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e030/logs
until [ -f $L/lgb_done.txt ]; do sleep 30; done
for c in C Cb; do for s in 101 102; do
  python experiments/e030_eval.py lgb --nest --cfg $c --split $s > $L/lgb_nest_${c}_s$s.txt 2>&1 || echo "FAIL nest $c $s" >> $L/v3_fail.txt
done; done
echo DONE > $L/v3c_done.txt
