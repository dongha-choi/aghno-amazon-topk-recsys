#!/bin/bash
cd "$(dirname "$0")/../.."
run() { echo "$(date +%T) start $1"; timeout 3h .venv/bin/python experiments/e037_final.py lgb --qweight --presample 120 --sim $2 --out-tag $1 > experiments/e064/logs/final_$1.txt 2>&1; echo "$(date +%T) end $1 rc=$?"; }
run e065_lgb6qw_sim_s345 "--stores r101,r102,r103,r104,s42,s7 --rounds 1200 --seeds 3,4,5"
run e065_lgb8qw_sim_s012 "--rounds 850 --seeds 0,1,2"
run e065_lgb8qw_sim_s345 "--rounds 850 --seeds 3,4,5"
