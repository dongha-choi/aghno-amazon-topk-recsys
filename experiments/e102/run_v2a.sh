cd ~/kaggle/amazon-topk
.venv/bin/python -W ignore experiments/e102_feats.py r101 n101 > experiments/e102/feats.txt 2>&1 && \
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --cf2 --split 101 --rep 1 > experiments/e102/lgb_s101_r1.txt 2>&1
