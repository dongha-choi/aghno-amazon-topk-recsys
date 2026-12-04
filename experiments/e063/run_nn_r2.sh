#!/bin/bash
cd "$(dirname "$0")/../.."
for s in 101 102; do
  echo "$(date +%T) start nn s$s r2"
  timeout 90m .venv/bin/python experiments/e030_eval.py nn --split $s --rep 2 --plusnest --tag _pn > experiments/e063/logs/nn_pn_s${s}_r2.txt 2>&1
  echo "$(date +%T) end nn s$s r2 rc=$?"
done
