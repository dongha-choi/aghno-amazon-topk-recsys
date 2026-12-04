#!/bin/bash
# waits for the E028 chain, then retrains the E027 base LightGBM (r1, r2) with eval scores saved
cd "$(dirname "$0")/../.."
while [ ! -f experiments/e028/logs/chain.txt ] || ! grep -q "DONE\|FAIL" experiments/e028/logs/chain.txt; do sleep 30; done
L=experiments/e029/logs
for r in 1 2; do python experiments/e029_nn.py lgb --rep $r > $L/lgb_r$r.txt 2>&1 || { echo FAIL > $L/lgb_done.txt; exit 1; }; done
echo DONE > $L/lgb_done.txt
