#!/bin/bash
# E106 seed extension (6 -> 24 models): fixed rounds 325 / 525, seeds 3..11. Run ALONE (RAM up to ~20 GB)
cd ~/kaggle/amazon-topk; L=experiments/e106_logs; SC=data/processed/scores; P=.venv/bin/python; A="--qweight --presample 120 --ce2 --cf2 --ur --c3"
for s in 3,4,5 6,7,8 9,10,11; do t=${s//,/}
[ -f $SC/e106_lgb6_s$t.parquet ] || $P experiments/e037_final.py lgb $A --stores r101,r102,r103,r104,s42,s7 --seeds $s --rounds 325 --out-tag e106_lgb6_s$t > $L/lgb6_s$t.txt 2>&1
[ -f $SC/e106_lgb8_s$t.parquet ] || $P experiments/e037_final.py lgb $A --seeds $s --rounds 525 --out-tag e106_lgb8_s$t > $L/lgb8_s$t.txt 2>&1
done
