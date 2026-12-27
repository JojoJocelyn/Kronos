"""Coinbase Exchange public candle API (no credentials needed).

Docs: https://docs.cdp.coinbase.com/exchange/reference/exchangerestapi_getproductcandles
Response rows: [bucket_start_unix, low, high, open, close, volume(base asset)].
At most 300 candles per request, newest first. Buckets with no trades are omitted.
Coinbase does NOT return quote turnover, so `amount` is approximated (see candles.py).
"""
import time

import pandas as pd
import requests

BASE_URL = "https://api.exchange.coinbase.com"
INTERVAL_SECONDS = {"1h": 3600, "1d": 86400, "5m": 300}
MAX_PER_REQUEST = 300


def get_product(product_id: str) -> dict:
    r = requests.get(f"{BASE_URL}/products/{product_id}", timeout=30)
    r.raise_for_status()
    return r.json()


def _get(url, params, retries=5):
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(1.0 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def fetch_candles(product_id: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch raw candles with bucket start in [start, end). Returns rows sorted ascending, UTC."""
    step = INTERVAL_SECONDS[interval]
    start = pd.Timestamp(start).tz_convert("UTC") if pd.Timestamp(start).tzinfo else pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end).tz_convert("UTC") if pd.Timestamp(end).tzinfo else pd.Timestamp(end, tz="UTC")
    rows = []
    chunk_start = start
    while chunk_start < end:
        # Coinbase treats start/end as inclusive bucket bounds; request 300 buckets at a time.
        chunk_end = min(chunk_start + pd.Timedelta(seconds=step * (MAX_PER_REQUEST - 1)), end - pd.Timedelta(seconds=step))
        if chunk_end < chunk_start:
            break
        data = _get(f"{BASE_URL}/products/{product_id}/candles",
                    {"granularity": step, "start": chunk_start.isoformat(), "end": chunk_end.isoformat()})
        rows.extend(data)
        chunk_start = chunk_end + pd.Timedelta(seconds=step)
        time.sleep(0.15)  # stay well under the public rate limit

    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
    df["open_time"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.drop(columns="t")
    df = df[(df["open_time"] >= start) & (df["open_time"] < end)]
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    return df[["open_time", "open", "high", "low", "close", "volume"]]
