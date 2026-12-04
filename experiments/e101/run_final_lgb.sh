#!/bin/bash
# E101 final LGB: E041 / E042 configs + --ce2 (seeds 0 1 2, inner-curve rounds), then 3 more seeds each at the chosen rounds
cd ~/kaggle/amazon-topk; L=experiments/e101/logs; SC=data/processed/scores
[ -f $SC/e101_lgb6_ce2.parquet ] || .venv/bin/python experiments/e037_final.py lgb --qweight --presample 120 --ce2 --stores r101,r102,r103,r104,s42,s7 --out-tag e101_lgb6_ce2 > $L/lgb6.txt 2>&1
[ -f $SC/e101_lgb8_ce2.parquet ] || .venv/bin/python experiments/e037_final.py lgb --qweight --presample 120 --ce2 --out-tag e101_lgb8_ce2 > $L/lgb8.txt 2>&1
git checkout -- experiments/e037/curves_final_lgb_qw.npy
