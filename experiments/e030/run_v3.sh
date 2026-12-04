#!/bin/bash
# nested-store (train 80% hist -> eval 90% hist) evaluation: build n102 after n101, NN (GPU) when stores exist,
# LightGBM after the V2 LightGBM chain
cd "$(dirname "$0")/../.."
L=experiments/e030/logs
until grep -q "cands/user" $L/nest_101.txt 2>/dev/null; do sleep 30; done
python experiments/e030_eval.py nest --split 102 > $L/nest_102.txt 2>&1
( until [ -f $L/nn_done.txt ]; do sleep 30; done
  for q in train store; do for s in 101 102; do
    python experiments/e030_eval.py nn --nest --split $s --qmode $q > $L/nn_nest_${q}_s$s.txt 2>&1 || echo "FAIL nn nest $q $s" >> $L/v3_fail.txt
  done; done; echo DONE > $L/v3_nn_done.txt ) &
until [ -f $L/lgb_done.txt ]; do sleep 30; done
for s in 101 102; do
  python experiments/e030_eval.py lgb --nest --cfg fix --split $s > $L/lgb_nest_fix_s$s.txt 2>&1 || echo "FAIL lgb nest $s" >> $L/v3_fail.txt
done
wait
echo DONE > $L/v3_done.txt
