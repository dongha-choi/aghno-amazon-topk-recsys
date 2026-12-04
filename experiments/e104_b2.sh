cd ~/kaggle/amazon-topk
while kill -0 $(cat experiments/e104_pid) 2>/dev/null; do sleep 5; done
.venv/bin/python -W ignore experiments/e104_tune_b2.py b '[{"b":0.3,"wc":60,"g":5,"lam":50},{"b":0.3,"wc":20,"g":10,"lam":50},{"b":0.3,"wc":60,"g":15,"lam":50},{"b":0.3,"wc":20,"g":5,"lam":150},{"b":0.0,"wc":20,"g":5,"lam":50},{"b":0.3,"wc":150,"g":15,"lam":50},{"b":0.3,"wc":60,"g":5,"lam":150}]' > experiments/e104_b2.txt 2>&1
