#!/bin/bash
cd /home/carma/kaggle/amazon-topk
.venv/bin/python experiments/e030_eval.py nest --split 102 --nest-ver b > experiments/e067/logs/build_n102b.txt 2>&1 && \
.venv/bin/python experiments/e063_simfeat.py build --stores n102b >> experiments/e067/logs/build_n102b.txt 2>&1
echo done > experiments/e067/logs/build_n102b_done.txt
