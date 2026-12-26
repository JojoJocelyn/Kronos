import sys,time; sys.path.insert(0,".")
import json, numpy as np, pandas as pd
from src.inference import sampler as s
out="outputs/smoke_5path/"; cfg=json.load(open("configs/default.json")); sm=cfg["sampling"]
d=pd.read_csv(out+"prices_yahoo.csv",parse_dates=["date"]); d["amount"]=d.volume*d[["open","high","low","close"]].mean(axis=1)
dates=sorted(d.date.unique()); T=sorted(d.ticker.unique()); L,H,N=256,20,100
assert (d.groupby("ticker").date.count()==len(dates)).all(), "missing sessions"
bad=(d.high<d[["open","close","low"]].max(axis=1)-1e-6)|(d.low>d[["open","close"]].min(axis=1)+1e-6)|(d[["open","high","low","close"]]<=0).any(axis=1)
print("OHLC violations:",int(bad.sum()),"sessions:",len(dates))
c=len(dates)-H-1; cutoff,fut=pd.Timestamp(dates[c]),pd.DatetimeIndex(dates[c+1:]); print("cutoff",cutoff.date(),"5d end",fut[4].date(),"20d end",fut[19].date())
W={t:d[d.ticker==t].sort_values("date").reset_index(drop=True) for t in T}; ctx={t:W[t].iloc[c-L+1:c+1] for t in T}
tok,m=s.load_model(cfg["model"],"mps"); t0=time.time(); P=[];cr=[]
for i in range(0,len(T),4):
    p,r=s.sample_paths(tok,m,[ctx[t] for t in T[i:i+4]],T[i:i+4],fut,str(cutoff.date()),N,sm["seed"],"mps",T=sm["T"],top_k=sm["top_k"],top_p=sm["top_p"]); P.append(p);cr.append(r)
P=np.concatenate(P); print("seconds",round(time.time()-t0,1),"clip rate max",np.concatenate(cr).max())
np.save(out+"paths_100.npy",P)
p0=np.array([ctx[t].close.iloc[-1] for t in T]); pd.set_option("display.width",200)
rank=lambda x: pd.Series(x).rank(ascending=False,method="first").astype(int).values
sp=lambda a,b: pd.Series(a).rank().corr(pd.Series(b).rank())
for h in (5,20):
    R=P[:,:,h-1,3]/p0[:,None]-1; act=np.array([W[t].close.iloc[c+h] for t in T])/p0-1; r5=R[:,:5]
    f=pd.DataFrame({"ticker":T,"last_close":p0.round(2),"exp_ret5":r5.mean(1),"se5":r5.std(1,ddof=1)/5**.5,"min5":r5.min(1),"max5":r5.max(1),"up5":(r5>0).sum(1),"rank5":rank(r5.mean(1)),
      "exp_ret100":R.mean(1),"se100":R.std(1,ddof=1)/10,"rank100":rank(R.mean(1)),"actual":act,"actual_rank":rank(act)})
    f["cutoff"]=cutoff.date(); f["horizon"]=h; f.sort_values("rank5").to_csv(out+f"ranking_h{h}.csv",index=False)
    print(f"\n=== horizon {h}\n",f.sort_values("rank5").drop(columns=["cutoff","horizon"]).round(4).to_string(index=False))
    if h==5: print("5 paths AAPL:",r5[T.index("AAPL")].round(4))
    B=R.reshape(len(T),-1)
    for n in (5,10,25,50):
        k=100//n; g=[B[:,j*n:(j+1)*n].mean(1) for j in range(k)]
        print(f"n={n}: rank corr between two independent {n}-path runs: {np.mean([sp(g[a],g[b]) for a in range(k) for b in range(a)]):.3f}; top-5 overlap {np.mean([len(set(np.argsort(-g[a])[:5])&set(np.argsort(-g[b])[:5])) for a in range(k) for b in range(a)]):.2f}/5; avg se {R.std(1,ddof=1).mean()/n**.5:.4f}")
    sd=R.mean(1).std(ddof=1); print("spread of exp ret across stocks",sd.round(4),"path sd",R.std(1,ddof=1).mean().round(4))
    C=np.array([ctx[t].close.values for t in T]); print("RankIC 5p",round(sp(r5.mean(1),act),3),"100p",round(sp(R.mean(1),act),3))
    print("corr of 100p score with: past5d",round(sp(R.mean(1),C[:,-1]/C[:,-6]-1),2),"past20d",round(sp(R.mean(1),C[:,-1]/C[:,-21]-1),2),"price z vs 256d mean",round(sp(R.mean(1),(C[:,-1]-C.mean(1))/C.std(1)),2))
    print("reversal baseline RankIC", round(sp(-(C[:,-1]/C[:,-6]-1),act),3), "momentum(256d)", round(sp(C[:,-1]/C[:,0]-1,act),3), "| mean pred",R.mean().round(4),"mean actual",act.mean().round(4))
