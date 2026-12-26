import sys,time,json; sys.path.insert(0,".")
import numpy as np, pandas as pd
from src.inference import sampler as s
O="outputs/lookback_study/"; cfg=json.load(open("configs/default.json")); sm=cfg["sampling"]
d=pd.read_csv(O+"prices_yahoo.csv",parse_dates=["date"]); d["amount"]=d.volume*d[["open","high","low","close"]].mean(axis=1)
dates=pd.DatetimeIndex(sorted(d.date.unique())); T=sorted(d.ticker.unique())
assert (d.groupby("ticker").date.count()==len(dates)).all() and not d[s.FEATURES].isna().any().any()
W={t:d[d.ticker==t].sort_values("date").reset_index(drop=True) for t in T}
wk=pd.Series(dates,index=dates).groupby(dates.to_period("W")).last()
a,b=map(pd.Timestamp,cfg["backtest"]["validation"])
idx=[dates.get_loc(x) for x in wk if x>=a and dates.get_loc(x)+20<len(dates) and dates[dates.get_loc(x)+20]<b]
print("origins",len(idx),dates[idx[0]].date(),dates[idx[-1]].date(),flush=True)
tok,m=s.load_model(cfg["model"],"mps"); out=np.empty((3,len(idx),len(T),10,20),"f4")
for l,L in enumerate((64,128,256)):
    t0=time.time()
    for j,c in enumerate(idx):
        for i in range(0,20,10):
            p,_=s.sample_paths(tok,m,[W[t].iloc[c-L+1:c+1] for t in T[i:i+10]],T[i:i+10],dates[c+1:c+21],str(dates[c].date()),10,sm["seed"],"mps",T=1.0,top_k=0,top_p=.9)
            out[l,j,i:i+10]=p[...,3]
    print("L",L,round(time.time()-t0),"s",flush=True)
np.savez(O+"forecasts.npz",close_paths=out,origin_idx=idx,lookbacks=[64,128,256],tickers=T,origins=dates[idx].strftime("%Y-%m-%d").values.astype(str))
