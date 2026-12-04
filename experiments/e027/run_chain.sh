#!/bin/bash
# E027 chain: base r1 (copy of E026 fix_r1), base r2, new r1, new r2 -> compare -> final if passed
cd "$(dirname "$0")/../.."
L=experiments/e027/logs
for run in "base 1" "base 2" "new 1" "new 2"; do set -- $run
  python experiments/e027_full.py oof --config $1 --rep $2 > $L/oof_$1_r$2.txt 2>&1 || { echo "FAIL oof $1 r$2" > $L/chain.txt; exit 1; }
done
python experiments/e027_full.py compare > $L/compare.txt 2>&1 || { echo "FAIL compare" > $L/chain.txt; exit 1; }
if python -c "import json,sys; sys.exit(0 if json.load(open('experiments/e027/compare.json'))['pass'] else 1)"; then
  python experiments/e027_full.py final > $L/final.txt 2>&1 || { echo "FAIL final" > $L/chain.txt; exit 1; }
  echo "CHAIN_DONE pass" > $L/chain.txt
else
  echo "CHAIN_DONE reject" > $L/chain.txt
fi
