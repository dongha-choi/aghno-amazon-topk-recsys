cd ~/kaggle/amazon-topk; A="--cfg fix --plusnest --qweight --tag _pnqw --ce2 --cf2 --ur --c3"
(.venv/bin/python experiments/e030_eval.py lgb $A --split 102 --rep 1 > experiments/e106_lgb_s102_r1.txt 2>&1) &
sleep 60
.venv/bin/python experiments/e030_eval.py lgb $A --split 101 --rep 2 > experiments/e106_lgb_s101_r2.txt 2>&1
.venv/bin/python experiments/e030_eval.py lgb $A --split 102 --rep 2 > experiments/e106_lgb_s102_r2.txt 2>&1
wait
