cd ~/kaggle/amazon-topk
for e in e102 e104 e106; do .venv/bin/python -W ignore experiments/${e}_feats.py r102 n102 > experiments/${e}_feats_s102.txt 2>&1; done
