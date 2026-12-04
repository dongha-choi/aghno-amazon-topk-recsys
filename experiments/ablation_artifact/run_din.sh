#!/bin/bash
# artifact OFF DIN: E080 command with --nb 0 --no-artifact (15 nets, 8 stores), then V2 (E070 arch, reps 1 2)
cd ~/kaggle/amazon-topk; L=experiments/ablation_artifact/logs
for i in $(seq 240); do kill -0 $(cat experiments/e095/pid) 2>/dev/null || break; sleep 30; done
date
.venv/bin/python experiments/e064_din.py --final --sim --arch din2 --lcap 32 --nb 0 --no-artifact --stores r101,r102,r103,r104,s42,s7,n101,n102 --n-models 15 --epochs 6 --out-tag abl_noart_din8st > $L/din_final_noart.txt 2>&1
for s in 101 102; do for r in 1 2; do
.venv/bin/python experiments/e064_din.py --split $s --rep $r --sim --arch din2 --lcap 32 --nb 0 --no-artifact --epochs 6 --n-models 2 --tag e070 > $L/din_v2_noart_s${s}_r$r.txt 2>&1
done; done
date
