import numpy as np, pandas as pd
O="outputs/lookback_study/"; z=np.load(O+"forecasts.npz"); P=z["close_paths"]; idx=z["origin_idx"]; T=list(z["tickers"])
C=pd.read_csv(O+"prices_yahoo.csv").pivot(index="date",columns="ticker",values="close")[T].to_numpy()
p0=C[idx]; rk=lambda x: pd.DataFrame(x).rank(axis=1).to_numpy()
def ic(a,b):
    a,b=rk(a),rk(b); a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.sqrt((a**2).sum(1)*(b**2).sum(1))
def pic(a,b,c): r,s,t=ic(a,b),ic(a,c),ic(b,c); return (r-s*t)/np.sqrt((1-s**2)*(1-t**2))
def ci(x,k,n=5000):
    r=np.random.default_rng(0); m=len(x); q=int(np.ceil(m/k)); st=r.integers(0,m-k+1,(n,q)); i=(st[:,:,None]+np.arange(k)).reshape(n,-1)[:,:m]
    return np.quantile(x[i].mean(1),[.025,.975]).round(3)
zs=lambda L: np.stack([-(C[c]-C[c-L+1:c+1].mean(0))/C[c-L+1:c+1].std(0) for c in idx])
rev=lambda n: np.stack([-(C[c]/C[c-n]-1) for c in idx])
base={"below_avg_64":zs(64),"below_avg_128":zs(128),"below_avg_256":zs(256),"reversal_5d":rev(5),"momentum_12_1":np.stack([C[c-21]/C[c-252]-1 for c in idx])}
rows=[]
for h,k in ((5,4),(20,8)):
    act=C[idx+h]/p0-1; S={}
    for l,L in enumerate((64,128,256)): S[f"kronos_{L}"]=P[l,:,:,:,h-1]/p0[...,None]-1
    ics={}
    for n,v in {**S,**base}.items():
        f=v.mean(-1) if n in S else v; x=ic(f,act); ics[n]=x
        r=dict(h=h,model=n,mean_ic=x.mean(),ci=ci(x,k),sd=x.std(ddof=1),pos=(x>0).mean())
        o=np.argsort(-f,1); A=np.take_along_axis(act,o,1); r["top5_minus_bot5"]=(A[:,:5].mean(1)-A[:,-5:].mean(1)).mean()
        if n in S:
            L=n.split("_")[1]; r|=dict(mae=abs(f-act).mean(),mae_zero=abs(act).mean(),mean_abs_pred=abs(f).mean(),mean_abs_act=abs(act).mean(),dir_acc=((f>0)==(act>0)).mean(),up_rate=(act>0).mean(),
              corr_below_avg=ic(f,base[f"below_avg_{L}"]).mean(),agree5v5=ic(v[...,:5].mean(-1),v[...,5:].mean(-1)).mean(),ic_net_of_avg=pic(f,act,base[f"below_avg_{L}"]).mean(),net_ci=ci(pic(f,act,base[f"below_avg_{L}"]),k))
        rows.append(r)
    for a,b in ((64,256),(128,256),(64,128)): x=ics[f"kronos_{a}"]-ics[f"kronos_{b}"]; print(f"h{h} IC diff {a}-{b}: {x.mean():.3f}",ci(x,k))
    hf=len(idx)//2; print(f"h{h} halves",{n:(x[:hf].mean().round(3),x[hf:].mean().round(3)) for n,x in ics.items()})
R=pd.DataFrame(rows).round(4); R.to_csv(O+"scores.csv",index=False); pd.set_option("display.width",260,"display.max_columns",30); print(R.to_string(index=False))
