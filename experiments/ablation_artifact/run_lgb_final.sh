#!/bin/bash
# artifact OFF final LGBs: same commands as E041 / E042 (seeds 0 1 2, round curve) + --no-artifact
cd ~/kaggle/amazon-topk; L=experiments/ablation_artifact/logs
# wait (max 30 min) until E095 has passed its memory-heavy data load
for i in $(seq 60); do grep -q "ep 1:" experiments/e095/final.txt && break; kill -0 $(cat experiments/e095/pid) 2>/dev/null || break; sleep 30; done
date
.venv/bin/python experiments/e037_final.py lgb --qweight --presample 120 --no-artifact --stores r101,r102,r103,r104,s42,s7 --out-tag abl_noart_e041 > $L/lgb_e041_noart.txt 2>&1
.venv/bin/python experiments/e037_final.py lgb --qweight --presample 120 --no-artifact --out-tag abl_noart_e042 > $L/lgb_e042_noart.txt 2>&1
date
