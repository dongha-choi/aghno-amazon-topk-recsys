#!/bin/bash
# E106 final LGB (6 models): E101 configs + --cf2 --ur --c3, inner-curve rounds. Run ALONE (RAM ~20 GB)
cd ~/kaggle/amazon-topk; L=experiments/e106_logs; mkdir -p $L; SC=data/processed/scores; A="--qweight --presample 120 --ce2 --cf2 --ur --c3"
[ -f $SC/e106_lgb6.parquet ] || .venv/bin/python experiments/e037_final.py lgb $A --stores r101,r102,r103,r104,s42,s7 --out-tag e106_lgb6 > $L/lgb6.txt 2>&1
[ -f $SC/e106_lgb8.parquet ] || .venv/bin/python experiments/e037_final.py lgb $A --out-tag e106_lgb8 > $L/lgb8.txt 2>&1
