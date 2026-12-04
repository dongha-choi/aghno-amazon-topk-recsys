#!/bin/bash
# E023 step 1 chain: oof a (parallel with extend) -> wait for extend -> oof b -> oof c -> compare
cd "$(dirname "$0")/../.."
L=experiments/e023/logs
python experiments/e023_full.py oof --variant a > $L/oof_a.txt 2>&1 || { echo "FAIL oof a" > $L/chain.txt; exit 1; }
while [ ! -f experiments/e023/extend.json ]; do
  pgrep -f "e023_full.py extend" > /dev/null || { echo "FAIL extend" > $L/chain.txt; exit 1; }
  sleep 30
done
for v in b c; do
  python experiments/e023_full.py oof --variant $v > $L/oof_$v.txt 2>&1 || { echo "FAIL oof $v" > $L/chain.txt; exit 1; }
done
python experiments/e023_full.py compare > $L/compare.txt 2>&1
echo "CHAIN_DONE $?" > $L/chain.txt
