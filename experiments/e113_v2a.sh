cd ~/kaggle/amazon-topk; s=${1:-101}
for r in 1 2; do .venv/bin/python experiments/e064_din.py --split $s --rep $r --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --ce2 --e106 --e108 --pair --tag e113 > experiments/e113_din_s${s}_r$r.txt 2>&1; done
