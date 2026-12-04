cd ~/kaggle/amazon-topk
for e in e102 e104 e106; do .venv/bin/python -W ignore experiments/${e}_feats.py r103 r104 s42 s7 full > experiments/${e}_feats_final.txt 2>&1; done
