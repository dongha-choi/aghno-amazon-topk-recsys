cd ~/kaggle/amazon-topk
(.venv/bin/python experiments/e101_feats.py r103 r104 s42 s7 full > experiments/e101/feats.txt 2>&1
for r in 1 2; do .venv/bin/python experiments/e064_din.py --split 102 --rep $r --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --ce2 --tag e101 > experiments/e101/din_s102_r$r.txt 2>&1; done) &
(.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --split 102 --rep 1 > experiments/e101/lgb_s102_r1.txt 2>&1) &
sleep 120
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --split 101 --rep 2 > experiments/e101/lgb_s101_r2.txt 2>&1
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --split 102 --rep 2 > experiments/e101/lgb_s102_r2.txt 2>&1
wait
