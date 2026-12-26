"""Yahoo daily bars for every S&P 500 member between 2010 and 2025-05-30. Run with a Python that has yfinance.

Nothing after 2025-07-01 is requested, so the final test period stays unseen.
"""
import difflib
import re
from pathlib import Path

import pandas as pd
import yfinance as yf

OUT = Path(__file__).resolve().parents[1] / "outputs" / "pilot"
START, END = "2008-12-01", "2025-07-02"
RENAMED = {"FI": "FISV", "MMC": "MRSH", "BK": "BNY"}  # checked by name and price on 2026-12-24


def words(name):
    drop = {"inc", "corp", "corporation", "company", "co", "the", "plc", "ltd", "group", "holdings", "holding", "and"}
    return [w for w in re.findall(r"[a-z0-9]+", str(name).lower()) if w not in drop]


def same_company(a, b):
    a, b = words(a), words(b)
    return bool(a and b) and (a[0] == b[0] or difflib.SequenceMatcher(None, " ".join(a), " ".join(b)).ratio() > 0.6)


def main():
    m = pd.read_csv(OUT / "membership_fja05680.csv", parse_dates=["start_date", "end_date"])
    m = m[(m["start_date"] <= "2025-05-30") & (m["end_date"].isna() | (m["end_date"] > "2010-01-01"))]
    tickers = sorted(m["ticker"].unique())
    symbol = {t: RENAMED.get(t, t.replace(".", "-")) for t in tickers}
    frames, log = [], []
    for i in range(0, len(tickers), 50):
        batch = tickers[i:i + 50]
        px = yf.download([symbol[t] for t in batch], start=START, end=END, auto_adjust=False, actions=True,
                         progress=False, group_by="ticker")
        for t in batch:
            g = px[symbol[t]].dropna(subset=["Close"]) if symbol[t] in px.columns.get_level_values(0) else []
            if len(g) == 0:
                log.append((t, "no data", ""))
                continue
            rows = m[m["ticker"] == t]
            if rows["end_date"].notna().any() and t not in RENAMED:  # ticker may since belong to someone else
                try:
                    now = yf.Ticker(symbol[t]).info.get("longName")
                except Exception as e:  # noqa: BLE001 - recorded, and the ticker is excluded
                    now = f"lookup failed: {e}"[:60]
                if not same_company(rows["company"].iloc[-1], now):
                    log.append((t, "name mismatch", f"{rows['company'].iloc[-1]} | {now}"))
                    continue
            g = g.reset_index()
            g.columns = [str(c).lower().replace(" ", "_") for c in g.columns]
            frames.append(g.assign(ticker=t))
    out = pd.concat(frames)
    out.to_csv(OUT / "prices_yahoo.csv", index=False)
    log = pd.DataFrame(log, columns=["ticker", "reason", "detail"])
    log.to_csv(OUT / "fetch_exclusions.csv", index=False)
    print("needed", len(tickers), "kept", out["ticker"].nunique(), "rows", len(out), out["date"].min(), out["date"].max())
    print(log["reason"].value_counts().to_string())
    print(log[log["reason"] != "no data"].to_string())


if __name__ == "__main__":
    main()
