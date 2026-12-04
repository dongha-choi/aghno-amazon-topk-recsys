#!/bin/bash
# E025 OOF chain: base/new x rep 1/2, then compare
cd "$(dirname "$0")/../.."
L=experiments/e025/logs
for r in 1 2; do for c in base new; do
  python experiments/e025_full.py oof --config $c --rep $r > $L/oof_${c}_r$r.txt 2>&1 || { echo "FAIL oof $c r$r" > $L/oof_chain.txt; exit 1; }
done; done
python experiments/e025_full.py compare > $L/compare.txt 2>&1
echo "CHAIN_DONE $?" > $L/oof_chain.txt
