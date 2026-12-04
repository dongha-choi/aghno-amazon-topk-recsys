cd ~/kaggle/amazon-topk
for f in ials knn uknn; do .venv/bin/python -W ignore experiments/e102_tune.py $f > experiments/e102/tune_$f.txt 2>&1; done
