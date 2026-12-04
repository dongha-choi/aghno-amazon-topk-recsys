import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e030_eval as E, pandas as pd, v2_judge as VJ
from src import ranker as RK
splits=[101,102]; reps=[1,2]; T={}
for s in splits:
    _, gt = E.gt_of(s)
    for fo,(tr,ev) in E.fold_users().items():
        f=fo.replace("->",""); k=pd.read_parquet(E.SC/f"lgb_fix_pnqw_s{s}_r1_{f}.parquet",columns=["user_id","item_id"])
        l,d,o=(VJ.comp(k,r,s,f,reps) for r in ("lgb_fix_pnqwce2cf2urc3","dine110ce2e106e108sim_nb3","dine070sim_nb3"))
        for nm,v in (("base",l+d),("avg e110+e080",l+.5*d+.5*o),(".75/.25",l+.75*d+.25*o),("1.0+0.5 old",l+d+.5*o),("w1.5",l+1.5*d),("w0.75",l+.75*d),("w2",l+2*d)):
            h,dd=RK.hits(RK.top20(k.user_id.to_numpy(),k.item_id.to_numpy(),v),gt,ev); T.setdefault(nm,{})[(s,f)]=(h.sum(),dd.sum())
def R(c,ss=None): v=[x for k,x in T[c].items() if ss is None or k[0]==ss]; return sum(a for a,_ in v)/sum(b for _,b in v)
for c in T: print(f"{c:15s} {R(c):.5f} {R(c)-R('base'):+.5f}",{s:round(float(R(c,s)-R('base',s)),5) for s in splits})
