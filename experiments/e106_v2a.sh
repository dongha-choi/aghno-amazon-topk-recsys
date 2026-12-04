cd ~/kaggle/amazon-topk
.venv/bin/python -W ignore experiments/e106_feats.py r101 n101 > experiments/e106_feats.txt 2>&1 && \
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --cf2 --ur --c3 --split 101 --rep 1 > experiments/e106_lgb_s101_r1.txt 2>&1
