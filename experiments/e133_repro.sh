#!/bin/bash
# E133: reproduce final E128 (LGB6 E106 + 2.0 x DIN S4-EMA) under new tags; run after the DIN repro (PID in e133_pid) to avoid OOM
cd ~/kaggle/amazon-topk; while kill -0 $(cat experiments/e133_pid) 2>/dev/null; do sleep 30; done
A="--qweight --presample 120 --ce2 --cf2 --ur --c3"; L=experiments/e133_logs; mkdir -p $L
.venv/bin/python experiments/e037_final.py lgb $A --stores r101,r102,r103,r104,s42,s7 --out-tag e133_repro_lgb6 > $L/lgb6.txt 2>&1
.venv/bin/python experiments/e037_final.py lgb $A --out-tag e133_repro_lgb8 > $L/lgb8.txt 2>&1
.venv/bin/python experiments/e037_final.py submit --lgb-scores e133_repro_lgb6.parquet,e133_repro_lgb8.parquet --nn-scores e133_repro_din.parquet --w 2.0 --name e133_repro_e128 --best-file 20261202_e128_lgb6_dins4ema_w2.csv --note "E133: rebuild of E128 from scratch (repro check)" > $L/submit.txt 2>&1
echo DONE > $L/done.txt
