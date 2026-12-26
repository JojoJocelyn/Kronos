"""S&P 500 validation-year forecasts (Yahoo prices, membership as of each date). Research only.

Writes one file per lookback and date, so an interrupted run resumes. Outcomes are never read here.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference import sampler as s

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "sp500_validation"
LOOKBACKS, N_PATHS, H, BATCH = (128, 256), 10, 20, 40


def main(max_dates=None):
    cfg = json.loads((ROOT / "configs" / "default.json").read_text())
    sm = cfg["sampling"]
    px = pd.read_csv(OUT / "prices_yahoo.csv", parse_dates=["date"]).sort_values(["ticker", "date"])
    px["amount"] = px["volume"] * px[["open", "high", "low", "close"]].mean(axis=1)  # upstream's fallback
    dates = pd.DatetimeIndex(sorted(px["date"].unique()))
    by_ticker = {t: g.set_index("date") for t, g in px.groupby("ticker")}
    members = pd.read_csv(OUT / "membership_fja05680.csv", parse_dates=["start_date", "end_date"])

    start, end = map(pd.Timestamp, cfg["backtest"]["validation"])
    week_ends = pd.Series(dates, index=dates).groupby(dates.to_period("W")).last()
    origins = [i for i in dates.get_indexer(week_ends)
               if dates[i] >= start and i + H < len(dates) and dates[i + H] < end][:max_dates]
    device = s.pick_device(sm["device"])
    tokenizer, model = s.load_model(cfg["model"], device)
    (OUT / "forecasts").mkdir(exist_ok=True)

    for n, i in enumerate(origins):
        day = dates[i]
        window = dates[i - max(LOOKBACKS) + 1:i + 1]
        active = members[(members["start_date"] <= day) & (members["end_date"].isna() | (members["end_date"] > day))]
        contexts, excluded = {}, {}
        for t in sorted(active["ticker"].unique()):
            if t not in by_ticker:
                excluded[t] = "no Yahoo data"
                continue
            ctx = by_ticker[t].reindex(window)[s.FEATURES]
            top, bottom = ctx[["open", "close"]].max(axis=1), ctx[["open", "close"]].min(axis=1)
            tol = 1e-4 * ctx["close"]
            if ctx.isna().any().any():
                excluded[t] = "missing bars or short history"
            elif (ctx[["open", "high", "low", "close"]] <= 0).any().any() or (ctx["volume"] < 0).any():
                excluded[t] = "nonpositive price or negative volume"
            elif ((ctx["high"] < top - tol) | (ctx["low"] > bottom + tol)).any():
                excluded[t] = "OHLC bounds violated"
            else:
                contexts[t] = ctx.rename_axis("date").reset_index()
        tickers = list(contexts)
        for lookback in LOOKBACKS:
            path = OUT / "forecasts" / f"L{lookback}_{day:%Y-%m-%d}.npz"
            if path.exists():
                continue
            t0 = time.time()
            closes = []
            for j in range(0, len(tickers), BATCH):
                batch = tickers[j:j + BATCH]
                paths, _ = s.sample_paths(tokenizer, model, [contexts[t].tail(lookback) for t in batch], batch,
                                          dates[i + 1:i + H + 1], f"{day:%Y-%m-%d}", N_PATHS, sm["seed"], device,
                                          T=sm["T"], top_k=sm["top_k"], top_p=sm["top_p"])
                closes.append(paths[..., 3])
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, close_paths=np.concatenate(closes), tickers=tickers, excluded=json.dumps(excluded))
            tmp.rename(path)
            print(f"{n + 1}/{len(origins)} {day:%Y-%m-%d} L{lookback}: {len(tickers)} of {len(active)} stocks, "
                  f"{time.time() - t0:.0f}s, excluded {excluded if lookback == LOOKBACKS[0] else ''}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
