cd ~/kaggle/amazon-topk
.venv/bin/python -W ignore experiments/e108_feats.py r103 r104 s42 s7 full > experiments/e108_feats_final.txt 2>&1 && \
.venv/bin/python experiments/e064_din.py --final --sim --arch din2 --lcap 32 --nb 3 --ce2 --e106 --e108 --stores r101,r102,r103,r104,s42,s7,n101,n102 --n-models 15 --epochs 6 --out-tag e110_din_final > experiments/e110_final.txt 2>&1
