cd ~/kaggle/amazon-topk
while kill -0 $(cat experiments/e102/pid) 2>/dev/null; do sleep 10; done
.venv/bin/python -W ignore experiments/e102_tune.py ials2 > experiments/e102/tune_ials2.txt 2>&1
