#!/bin/bash
# E026 chain: seed-42 OOF baseline (fixed features), then the E018-C-style final model
cd "$(dirname "$0")/../.."
L=experiments/e026/logs
python experiments/e026_full.py oof > $L/oof.txt 2>&1 || { echo "FAIL oof" > $L/chain.txt; exit 1; }
python experiments/e026_full.py final > $L/final.txt 2>&1 || { echo "FAIL final" > $L/chain.txt; exit 1; }
echo "CHAIN_DONE" > $L/chain.txt
