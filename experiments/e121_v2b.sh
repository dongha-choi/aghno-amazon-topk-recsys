cd ~/kaggle/amazon-topk
for sr in "102 1" "101 2" "102 2"; do set -- $sr; .venv/bin/python experiments/e030_eval.py nn --cfg fix --plusnest --tag _e121 --ce2 --cf2 --ur --c3 --e108 --sim --split $1 --rep $2 > experiments/e121_nn_s$1_r$2.txt 2>&1; done
