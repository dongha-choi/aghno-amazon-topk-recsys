#!/bin/bash
cd "$(dirname "$0")/../.."
L=experiments/e029/logs
python experiments/e029_nn.py nn --rep 1 --tag _f0 --d-emb 0 --epochs 10 > $L/nn_f0_r1.txt 2>&1
python experiments/e029_nn.py nn --rep 1 --tag _e16 --d-emb 16 --emb-drop 0.3 --emb-lr-mult 0.1 --epochs 10 > $L/nn_e16_r1.txt 2>&1
python experiments/e029_nn.py nn --rep 1 --tag _lr3 --lr 3e-4 --emb-lr-mult 0.1 --epochs 10 > $L/nn_lr3_r1.txt 2>&1
echo DONE > $L/sweep_done.txt
