cd ~/kaggle/amazon-topk
for r in 1 2; do .venv/bin/python experiments/e064_din.py --split ${1:-101} --rep $r --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --ce2 --e106 --tag e109 > experiments/e109_din_s${1:-101}_r$r.txt 2>&1; done
