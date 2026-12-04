cd ~/kaggle/amazon-topk
(for r in 1 2; do .venv/bin/python experiments/e064_din.py --split 101 --rep $r --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --ce2 --tag e101 > experiments/e101/din_s101_r$r.txt 2>&1; done) &
.venv/bin/python experiments/e030_eval.py lgb --cfg fix --plusnest --qweight --tag _pnqw --ce2 --split 101 --rep 1 > experiments/e101/lgb_s101_r1.txt 2>&1
wait
