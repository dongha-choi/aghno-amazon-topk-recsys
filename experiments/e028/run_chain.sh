#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e028/logs
python experiments/e028_full.py fix > $L/fix.txt 2>&1 || { echo "FAIL fix" > $L/chain.txt; exit 1; }
for r in 1 2; do
  python experiments/e028_full.py oof --rep $r > $L/oof_ext_r$r.txt 2>&1 || { echo "FAIL oof $r" > $L/chain.txt; exit 1; }
done
python experiments/e028_full.py compare > $L/compare.txt 2>&1 || { echo "FAIL compare" > $L/chain.txt; exit 1; }
echo CHAIN_DONE > $L/chain.txt
