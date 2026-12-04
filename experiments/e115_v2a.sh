cd ~/kaggle/amazon-topk; s=${1:-101}
.venv/bin/python -W ignore experiments/e115_feats.py r$s n$s > experiments/e115_feats_s$s.txt 2>&1 && \
for r in 1 2; do .venv/bin/python experiments/e064_din.py --split $s --rep $r --sim --arch din2 --lcap 32 --nb 3 --n-models 2 --epochs 6 --ce2 --e106 --e108 --e115 --tag e115 > experiments/e115_din_s${s}_r$r.txt 2>&1; done
