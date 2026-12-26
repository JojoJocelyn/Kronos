"""Shared pilot data: price panels, point-in-time membership, weekly origins, training windows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.sampler import FEATURES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "pilot"
CFG = json.loads((ROOT / "configs" / "default.json").read_text())
HISTORY, FUTURE = 90, 20
TRAIN_END = pd.Timestamp("2024-07-01")  # every training label ends before this
VAL_START, VAL_END = map(pd.Timestamp, CFG["backtest"]["validation"])


class Panel:
    """Arrays indexed [date, ticker]; missing bars stay NaN."""

    def __init__(self):
        cache = OUT / "panel.npz"
        if not cache.exists():
            px = pd.read_csv(OUT / "prices_yahoo.csv", parse_dates=["date"])
            px["amount"] = px["volume"] * px[["open", "high", "low", "close"]].mean(axis=1)
            tol = 1e-4 * px["close"]
            bad = ((px["high"] < px[["open", "close"]].max(axis=1) - tol) | (px["low"] > px[["open", "close"]].min(axis=1) + tol)
                   | (px[["open", "high", "low", "close"]] <= 0).any(axis=1) | (px["volume"] <= 0))
            print(f"bars set to missing for bad OHLC, price or zero volume: {int(bad.sum())} of {len(px)}")
            px.loc[bad, FEATURES] = np.nan
            wide = {f: px.pivot(index="date", columns="ticker", values=f) for f in FEATURES}
            # a real session has bars for most of the listed names; drop stray dates
            ok = wide["close"].notna().sum(axis=1) > 0.5 * wide["close"].notna().sum(axis=1).median()
            close = wide["close"][ok]
            np.savez(cache, x=np.stack([wide[f][ok].to_numpy(np.float64) for f in FEATURES], axis=-1),
                     dates=close.index.values, tickers=close.columns.to_numpy(str))
        z = np.load(cache)
        self.x, self.dates, self.tickers = z["x"], pd.DatetimeIndex(z["dates"]), z["tickers"]
        m = pd.read_csv(OUT / "membership_fja05680.csv", parse_dates=["start_date", "end_date"])
        self.member = np.zeros(self.x.shape[:2], bool)
        col = {t: j for j, t in enumerate(self.tickers)}
        for r in m.itertuples():
            if r.ticker in col:
                end = r.end_date if pd.notna(r.end_date) else pd.Timestamp.max
                self.member[(self.dates >= r.start_date) & (self.dates < end), col[r.ticker]] = True
        self.close = self.x[..., 3]

    def complete(self, before, after):
        """[date, ticker] True when bars i-before+1 .. i+after all exist."""
        good = np.isfinite(self.x).all(axis=-1)
        c = np.vstack([np.zeros((1, good.shape[1]), int), np.cumsum(good, axis=0)])
        out = np.zeros_like(good)
        n = len(good)
        i = np.arange(before - 1, n - after)
        out[i] = (c[i + after + 1] - c[i - before + 1]) == before + after
        return out

    def weekly(self, start, label_end):
        s = pd.Series(np.arange(len(self.dates)), index=self.dates)
        last = s.groupby(self.dates.to_period("W")).last().to_numpy()
        return [i for i in last if self.dates[i] >= start and i + FUTURE < len(self.dates)
                and self.dates[i + FUTURE] < label_end]


def rank_corr(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])
