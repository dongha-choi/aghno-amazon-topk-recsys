#!/bin/bash
# E101 seed extension: same configs as run_final_lgb.sh, fixed rounds (375 / 400), seeds 3..11 (E053~E059 style)
cd ~/kaggle/amazon-topk; L=experiments/e101/logs; SC=data/processed/scores; P=.venv/bin/python
for s in 3,4,5 6,7,8 9,10,11; do t=${s//,/}
[ -f $SC/e101_lgb6_ce2_s$t.parquet ] || $P experiments/e037_final.py lgb --qweight --presample 120 --ce2 --stores r101,r102,r103,r104,s42,s7 --seeds $s --rounds 375 --out-tag e101_lgb6_ce2_s$t > $L/lgb6_s$t.txt 2>&1
[ -f $SC/e101_lgb8_ce2_s$t.parquet ] || $P experiments/e037_final.py lgb --qweight --presample 120 --ce2 --seeds $s --rounds 400 --out-tag e101_lgb8_ce2_s$t > $L/lgb8_s$t.txt 2>&1
done
