import sys,pandas as pd,yfinance as yf
O=sys.argv[1]+"/"; d=pd.read_csv(O+"membership_fja05680.csv",parse_dates=["start_date","end_date"])
a,b=pd.Timestamp("2024-07-05"),pd.Timestamp("2025-05-30")
for x in (a,b): print("members",x.date(),((d.start_date<=x)&(d.end_date.isna()|(d.end_date>x))).sum())
m=d[(d.start_date<=b)&(d.end_date.isna()|(d.end_date>a))]; T=sorted(m.ticker.unique()); print("tickers needed",len(T))
rows=[]
for i in range(0,len(T),50):
    q={t.replace(".","-"):t for t in T[i:i+50]}
    x=yf.download(list(q),start="2023-05-01",end="2025-07-02",auto_adjust=False,actions=True,progress=False,group_by="ticker")
    for y,t in q.items():
        if y in x.columns.get_level_values(0):
            r=x[y].dropna(subset=["Close"]).reset_index()
            if len(r): r["ticker"]=t; rows.append(r)
o=pd.concat(rows); o.columns=[str(c).lower().replace(" ","_") for c in o.columns]; o.to_csv(O+"prices_yahoo.csv",index=False)
got=set(o.ticker); print("got",len(got)); miss=m[~m.ticker.isin(got)]; print(miss.to_string(index=False)); miss.to_csv(O+"missing_from_yahoo.csv",index=False)
n=o.groupby("ticker").date.agg(["min","max","count"]); full=n["count"].max(); print("sessions",full); print(n[n["count"]<full].to_string())
