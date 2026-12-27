"""Candle hygiene: completeness, validation, gaps, context windows and future timestamps.

Convention: every candle covers the half-open UTC interval [open_time, close_time),
close_time = open_time + interval. A candle is complete only if close_time <= retrieval time.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.coinbase import INTERVAL_SECONDS

FEATURES = ["open", "high", "low", "close", "volume", "amount"]
AMOUNT_SOURCE_APPROX = "approx: volume * mean(open, high, low, close) (upstream KronosPredictor fallback; venue gives no quote turnover)"


def interval_delta(interval: str) -> pd.Timedelta:
    return pd.Timedelta(seconds=INTERVAL_SECONDS[interval])


def finalize(raw: pd.DataFrame, interval: str, retrieved_at: pd.Timestamp) -> pd.DataFrame:
    """Add close_time and approximate amount; drop candles not yet complete at retrieval."""
    df = raw.copy()
    df["close_time"] = df["open_time"] + interval_delta(interval)
    df = df[df["close_time"] <= retrieved_at].reset_index(drop=True)
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    return df[["open_time", "close_time"] + FEATURES]


def validate(df: pd.DataFrame, interval: str) -> dict:
    """Return a report of data-quality checks. Does not modify data."""
    step = interval_delta(interval)
    t = df["open_time"]
    report = {
        "rows": int(len(df)),
        "first_open_time": str(t.iloc[0]) if len(df) else None,
        "last_open_time": str(t.iloc[-1]) if len(df) else None,
        "utc": str(t.dt.tz) == "UTC",
        "aligned_to_interval": bool(((t - t.dt.floor(step)) == pd.Timedelta(0)).all()),
        "unique": bool(t.is_unique),
        "ascending": bool(t.is_monotonic_increasing),
        "ohlc_violations": int(((df["high"] < df[["open", "close"]].max(axis=1)) |
                                (df["low"] > df[["open", "close"]].min(axis=1)) |
                                (df["high"] < df["low"])).sum()),
        "nonpositive_prices": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
        "negative_volume_or_amount": int((df[["volume", "amount"]] < 0).any(axis=1).sum()),
        "nan_rows": int(df[FEATURES].isna().any(axis=1).sum()),
    }
    gaps = find_gaps(df, interval)
    report["missing_bars"] = int(gaps["missing_bars"].sum()) if len(gaps) else 0
    report["gap_count"] = int(len(gaps))
    report["largest_gaps"] = gaps.sort_values("missing_bars", ascending=False).head(5).astype(str).to_dict("records")
    zero_vol = df[df["volume"] == 0]
    report["zero_volume_bars"] = int(len(zero_vol))  # e.g. venue halts; kept as delivered
    report["zero_volume_examples"] = zero_vol["open_time"].astype(str).head(10).tolist()
    report["ok"] = (report["utc"] and report["aligned_to_interval"] and report["unique"] and report["ascending"]
                    and report["ohlc_violations"] == 0 and report["nonpositive_prices"] == 0
                    and report["negative_volume_or_amount"] == 0 and report["nan_rows"] == 0)
    return report


def find_gaps(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Missing bars between consecutive candles (no candle is invented)."""
    step = interval_delta(interval)
    diffs = df["open_time"].diff()
    idx = np.where(diffs > step)[0]
    return pd.DataFrame({
        "after": df["open_time"].iloc[idx - 1].values if len(idx) else [],
        "before": df["open_time"].iloc[idx].values if len(idx) else [],
        "missing_bars": ((diffs.iloc[idx] / step) - 1).astype(int).values if len(idx) else [],
    })


GAP_POLICIES = {
    "strict": "windows containing any missing bar are rejected",
    "halt_flat": "EXPERIMENTAL: up to max_filled bars missing from a window (Coinbase exchange halts) are inserted as "
                 "flat candles O=H=L=C=previous close, volume=amount=0, flagged filled=True; this mirrors the flat "
                 "zero-volume candles Coinbase itself emits during some halts. No trades are invented.",
}


def context_window(df: pd.DataFrame, cutoff: pd.Timestamp, lookback: int, interval: str,
                   gap_policy: str = "strict", max_filled: int = 0) -> pd.DataFrame:
    """The `lookback` bar slots ending at the last candle with close_time <= cutoff.

    `cutoff` is the information time: nothing closing after it may be used. Returns the window
    with a boolean `filled` column. Raises if history is short or gaps break `gap_policy`.
    """
    step = interval_delta(interval)
    hist = df[df["close_time"] <= cutoff]
    if hist.empty:
        raise ValueError(f"only 0 completed candles before {cutoff}, need {lookback}")
    last_open = hist["open_time"].iloc[-1]
    slots = pd.date_range(end=last_open, periods=lookback, freq=step)
    if hist["open_time"].iloc[0] > slots[0]:
        raise ValueError(f"only {len(hist)} completed candles before {cutoff}, need {lookback}")
    # include the bar before the window so a gap in the first slot can take its close
    win = hist[hist["open_time"] >= slots[0] - step].set_index("open_time").reindex(slots.insert(0, slots[0] - step))
    missing = win["close"].isna()
    missing.iloc[0] = False
    n_missing = int(missing.sum())
    if n_missing and (gap_policy == "strict" or n_missing > max_filled):
        raise ValueError(f"context window ending {cutoff} contains {n_missing} missing bars "
                         f"(gap_policy={gap_policy}, max_filled={max_filled})")
    prev_close = win["close"].ffill()
    for col in ["open", "high", "low", "close"]:
        win.loc[missing, col] = prev_close[missing]
    win.loc[missing, ["volume", "amount"]] = 0.0
    if win.iloc[1:][FEATURES].isna().any().any():
        raise ValueError(f"context window ending {cutoff} starts inside a gap (no previous close to carry)")
    win["filled"] = missing
    win = win.iloc[1:].rename_axis("open_time").reset_index()
    win["close_time"] = win["open_time"] + step
    return win[["open_time", "close_time"] + FEATURES + ["filled"]]


def future_open_times(last_open_time: pd.Timestamp, steps: int, interval: str) -> pd.DatetimeIndex:
    """Open times of the next `steps` candles. Crypto trades 24/7: no weekend/holiday skipping."""
    step = interval_delta(interval)
    return pd.date_range(last_open_time + step, periods=steps, freq=step)


def data_path(data_dir: Path, venue: str, pair: str, interval: str) -> Path:
    return Path(data_dir) / venue / f"{pair}_{interval}.parquet"


def save(df: pd.DataFrame, meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(path)
    meta = json.loads(Path(path).with_suffix(".meta.json").read_text())
    return df, meta
