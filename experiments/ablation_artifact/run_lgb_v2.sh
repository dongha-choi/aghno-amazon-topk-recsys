#!/bin/bash
# artifact OFF V2 LGB: E038 pnqw config + --no-artifact, reps 1 2
cd ~/kaggle/amazon-topk; L=experiments/ablation_artifact/logs
for r in 1 2; do for s in 101 102; do
# start only with >= 8 GB available (max wait 60 min)
for i in $(seq 120); do [ $(free -g | awk 'NR==2{print $7}') -ge 8 ] && break; sleep 30; done
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --no-artifact --split $s --rep $r > $L/lgb_v2_noart_s${s}_r$r.txt 2>&1
done; done
date
