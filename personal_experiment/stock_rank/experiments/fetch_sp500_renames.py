import sys,pandas as pd,yfinance as yf
O=sys.argv[1]+"/"; o=pd.read_csv(O+"prices_yahoo.csv",parse_dates=["date"]); rows=[o]
for new,old in {"FISV":"FI","MRSH":"MMC","BNY":"BK"}.items():
    t=yf.Ticker(new); r=t.history(start="2023-05-01",end="2025-07-02",auto_adjust=False)
    if not len(r): print(new,"no data"); continue
    r=r.reset_index(); r["Date"]=r["Date"].dt.tz_localize(None).dt.normalize(); r.columns=[str(c).lower().replace(" ","_") for c in r.columns]; r["ticker"]=old
    print(new,"->",old,t.info.get("longName"),len(r),"close 2024-07-05:",r.loc[r.date=="2024-07-05","close"].round(2).tolist())
    if len(r)==544 and old not in set(o.ticker): rows.append(r[[c for c in o.columns if c in r]])
pd.concat(rows).to_csv(O+"prices_yahoo.csv",index=False)
