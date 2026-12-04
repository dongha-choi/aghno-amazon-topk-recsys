cd ~/kaggle/amazon-topk
.venv/bin/python -W ignore experiments/e104_feats.py r101 n101 > experiments/e104_feats.txt 2>&1 && \
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --ur --split 101 --rep 1 > experiments/e104_lgb_s101_r1.txt 2>&1
