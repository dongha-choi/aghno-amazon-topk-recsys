#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e030/logs
for job in "lgb --cfg fix --split 101" "lgb --cfg fix --split 102" "lgb --cfg C --split 101" "lgb --cfg C --split 102" "lgb --cfg Cb --split 101" "lgb --cfg Cb --split 102" "old42 --cfg Cb"; do
  n=$(echo $job | tr ' ' '_' | tr -d '-')
  python experiments/e030_eval.py $job > $L/$n.txt 2>&1 || echo "FAIL $job" >> $L/lgb_fail.txt
done
echo DONE > $L/lgb_done.txt
