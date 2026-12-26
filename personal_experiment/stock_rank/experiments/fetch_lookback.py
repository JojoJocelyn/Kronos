import sys, yfinance as yf, pandas as pd
T="AAPL MSFT NVDA GOOGL AMZN META TSLA JPM BAC UNH LLY JNJ XOM CVX WMT KO PG CAT BA DIS".split()
d=yf.download(T,start="2023-05-01",end="2025-07-02",auto_adjust=False,actions=True,progress=False,group_by="ticker")
rows=[]
for t in T:
    x=d[t].dropna(subset=["Close"]).reset_index(); x["ticker"]=t; rows.append(x)
o=pd.concat(rows); o.columns=[str(c).lower().replace(" ","_") for c in o.columns]
o.to_csv(sys.argv[1],index=False)
g=o.groupby("ticker").date.agg(["min","max","count"]); print(g.to_string()); print(o[o.stock_splits>0][["ticker","date","stock_splits"]])
