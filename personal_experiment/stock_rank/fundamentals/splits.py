"""Every split and spin-off adjustment Yahoo has applied to our closes, up to today. Usage: python -m fundamentals.splits

Our closes were downloaded on 2026-12-24, so they carry splits made after the price file ends. Without these, old share
counts would not match the adjusted prices. Only split ratios are saved, never prices.
"""
import pandas as pd
import yfinance as yf

from pilot.data import OUT as PILOT_OUT
from pilot.fetch import RENAMED

tickers = sorted(pd.read_csv(PILOT_OUT / "prices_yahoo.csv", usecols=["ticker"])["ticker"].unique())
rows, failed = [], []
for t in tickers:
    try:
        s = yf.Ticker(RENAMED.get(t, t.replace(".", "-"))).splits
    except Exception as e:  # noqa: BLE001 - recorded; the company gets no market value
        failed.append((t, str(e)[:60]))
        continue
    rows += [(t, d.date(), r) for d, r in s.items()]
d = pd.DataFrame(rows, columns=["ticker", "date", "ratio"])
d.to_csv(PILOT_OUT.parent / "fundamentals" / "splits.csv", index=False)
print("splits", len(d), "after 2025-07-01:", d[d["date"].astype(str) > "2025-07-01"].values.tolist(), "failed", failed)
