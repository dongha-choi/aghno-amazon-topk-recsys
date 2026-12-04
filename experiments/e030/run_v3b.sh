#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e030/logs
until grep -q "cands/user" $L/nest_102.txt 2>/dev/null; do sleep 30; done
( for q in train store; do python experiments/e030_eval.py nn --nest --split 102 --qmode $q > $L/nn_nest_${q}_s102.txt 2>&1 || echo "FAIL nn nest $q 102" >> $L/v3_fail.txt; done
  echo DONE > $L/v3_nn_done.txt ) &
until [ -f experiments/e030/summary_lgb_fix_nest_s101_r1.json ]; do sleep 30; done
python experiments/e030_eval.py lgb --nest --cfg fix --split 102 > $L/lgb_nest_fix_s102.txt 2>&1 || echo "FAIL lgb nest 102" >> $L/v3_fail.txt
wait
echo DONE > $L/v3_done.txt
