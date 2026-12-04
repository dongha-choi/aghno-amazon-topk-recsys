cd ~/kaggle/amazon-topk
.venv/bin/python -W ignore experiments/e108_feats.py r101 n101 > experiments/e108_feats.txt 2>&1 && \
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --cf2 --ur --c3 --e108 --split 101 --rep 1 > experiments/e108_lgb_s101_r1.txt 2>&1
