#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e029/logs
until [ -f $L/lgb_done.txt ]; do sleep 30; done
python experiments/e029_nn.py lgb --rep 1 --no-artifact --lgb-tag _noart > $L/lgb_noart_r1.txt 2>&1
python experiments/e029_nn.py blend --tag _f0x5_noart --lgb-tag _noart > $L/blend_noart.txt 2>&1
echo DONE > $L/noart_done.txt
