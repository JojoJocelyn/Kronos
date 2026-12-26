import sys; sys.path.insert(0,"."); import numpy as np,pandas as pd
from score_validation import corr,block_ci,partial
O="outputs/sp500_validation/"; d=pd.read_csv(O+"predicted_vs_actual.csv"); C=pd.read_csv(O+"prices_yahoo.csv").pivot(index="date",columns="ticker",values="close")
d=d[d.lookback==256]; drop=set(sys.argv[1].split(","))
R=lambda x: pd.Series(np.asarray(x)).rank().to_numpy()
def net(a,y,Z):
    X=np.column_stack([np.ones(len(a))]+[R(z) for z in Z]); res=lambda v: R(v)-X@np.linalg.lstsq(X,R(v),rcond=None)[0]; return np.corrcoef(res(a),res(y))[0,1]
out={}
for h in(5,20):
  for day,g in d[d.horizon==h].groupby("date"):
    g=g[~g.ticker.isin(drop)]; i=C.index.get_loc(day); H=C[list(g.ticker)].to_numpy()[i-255:i+1]; y=g.actual_return.values; f=g.predicted_return.values
    z=-(H[-1]-H.mean(0))/H.std(0); pct=-(H[-1]/H.mean(0)-1); vol=np.diff(np.log(H),axis=0)[-60:].std(0); rev=-(H[-1]/H[-6]-1); mom=H[-21]/H[0]-1
    s=np.argsort(-f); q=np.argsort(-z)
    v=dict(ic=corr(f,y),rule=corr(z,y),net_z=partial(f,y,z),pct_rule=corr(pct,y),net_z_pct=net(f,y,[z,pct]),net_all=net(f,y,[z,pct,vol,rev,mom]),vol=corr(vol,y),top_bot_kronos=y[s[:50]].mean()-y[s[-50:]].mean(),top_bot_rule=y[q[:50]].mean()-y[q[-50:]].mean())
    for k,w in v.items(): out.setdefault((h,k),[]).append(w)
for (h,k),v in out.items():
    v=np.array(v); print(h,k,f"{v.mean():+.4f}",*[f"b{b}:[{lo:+.4f},{hi:+.4f}]" for b in((2,4,8) if h==5 else (8,)) for lo,hi in [block_ci(v,b,.975)]],f"pos {(v>0).mean():.2f} halves {v[:24].mean():+.3f}/{v[24:].mean():+.3f}")
