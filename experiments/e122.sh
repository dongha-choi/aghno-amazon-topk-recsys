cd ~/kaggle/amazon-topk
.venv/bin/python -W ignore experiments/e122_feats.py r103 > experiments/e122_feats.txt 2>&1 || exit 1
A="--cfg fix --tag _e122 --ce2 --cf2 --ur --c3 --e108 --split 103 --rep 1"
.venv/bin/python experiments/e030_eval.py nn $A > experiments/e122_base.txt 2>&1
.venv/bin/python experiments/e030_eval.py nn $A --c4 > experiments/e122_c4.txt 2>&1
