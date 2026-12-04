#!/bin/bash
# E133b: LGB repro with the final rounds fixed (E106: lgb6 325, lgb8 525 as recorded in e106_logs) -> no inner curve
cd ~/kaggle/amazon-topk; A="--qweight --presample 120 --ce2 --cf2 --ur --c3"; L=experiments/e133_logs
.venv/bin/python experiments/e037_final.py lgb $A --stores r101,r102,r103,r104,s42,s7 --rounds 325 --out-tag e133_repro_lgb6r > $L/lgb6r.txt 2>&1
.venv/bin/python experiments/e037_final.py lgb $A --rounds 525 --out-tag e133_repro_lgb8r > $L/lgb8r.txt 2>&1
.venv/bin/python experiments/e037_final.py submit --lgb-scores e133_repro_lgb6r.parquet,e133_repro_lgb8r.parquet --nn-scores e133_repro_din.parquet --w 2.0 --name e133_repro_e128 --best-file 20261202_e128_lgb6_dins4ema_w2.csv --note "E133: rebuild of E128 (fixed rounds 325/525)" > $L/submit.txt 2>&1
echo DONE > $L/done.txt
