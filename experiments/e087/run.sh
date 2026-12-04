#!/bin/bash
# E087 DIN2-nb3 + history self-attention (BST-style) V2. usage: run.sh <split> <wait_pid>
cd "$(dirname "$0")/../.."
[ "$2" != "0" ] && while kill -0 $2 2>/dev/null; do sleep 20; done
for r in 1 2; do
  [ -f experiments/e087/STOP ] && break
  .venv/bin/python experiments/e064_din.py --split $1 --rep $r --sim --arch din2 --lcap 32 --nb 3 --hsa --n-models 2 --epochs 6 --tag e070 > experiments/e087/v2_s$1_r$r.txt 2>&1
done
echo done > experiments/e087/done_s$1.txt
