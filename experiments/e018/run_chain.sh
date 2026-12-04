#!/bin/sh
# E018 overnight chain (desktop): wait for the s103/s104 build, then final C (3 objectives), final D, C cross-fit OOF.
cd "$(dirname "$0")/../.."
L=experiments/e018/logs
while pgrep -f "e018_full.py build" >/dev/null; do sleep 30; done
grep -q "r10s104: " $L/build.txt || { echo "build failed" > $L/chain_status.txt; exit 1; }
.venv/bin/python experiments/e018_full.py final --set C --objectives lambdarank rank_xendcg binary > $L/final_C.txt 2>&1 \
  && echo "C done" >> $L/chain_status.txt || { echo "C failed" >> $L/chain_status.txt; exit 1; }
.venv/bin/python experiments/e018_full.py final --set D > $L/final_D.txt 2>&1 \
  && echo "D done" >> $L/chain_status.txt || { echo "D failed" >> $L/chain_status.txt; exit 1; }
.venv/bin/python experiments/e018_full.py oof --set C > $L/oof_C.txt 2>&1 \
  && echo "OOF done" >> $L/chain_status.txt || echo "OOF failed" >> $L/chain_status.txt
