cd ~/kaggle/amazon-topk
while kill -0 $1 2>/dev/null; do sleep 10; done
.venv/bin/python -W ignore experiments/e112_tune.py > experiments/e112_tune.txt 2>&1
