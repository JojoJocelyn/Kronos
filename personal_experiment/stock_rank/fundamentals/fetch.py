"""Download SEC company facts (XBRL numbers) for the pilot tickers. Usage: python -m fundamentals.fetch

Ticker -> CIK comes from dated revisions of Wikipedia's S&P 500 list, so departed members are covered too.
"""
import gzip
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from pilot.data import ROOT, Panel

OUT = ROOT / "outputs" / "fundamentals"
AGENT = {"User-Agent": "stock-rank-research/1.0", "Accept-Encoding": "gzip"}
WIKI = "https://en.wikipedia.org/w/"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        b = r.read()
        return gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b


def cik_map():
    path = OUT / "ticker_cik.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    days = pd.date_range("2014-07-01", "2025-07-01", freq="6MS")  # no CIK column before mid-2014
    for day in days:
        q = urllib.parse.urlencode({"action": "query", "prop": "revisions", "titles": "List of S&P 500 companies",
                                    "rvlimit": 1, "rvstart": f"{day:%Y-%m-%d}T00:00:00Z", "rvprop": "ids|timestamp",
                                    "format": "json", "formatversion": 2})
        rev = json.loads(get(WIKI + "api.php?" + q))["query"]["pages"][0]["revisions"][0]["revid"]
        time.sleep(15)
        found = 0
        for t in pd.read_html(io.StringIO(get(f"{WIKI}index.php?oldid={rev}").decode()), converters={"CIK": str}):
            t.columns = [str(c) for c in t.columns]
            sym = next((c for c in t.columns if c.lower().startswith(("symbol", "ticker"))), None)
            if sym and "CIK" in t.columns:
                name = next(c for c in t.columns if c.lower().startswith(("security", "company")))
                for s, c, n in zip(t[sym], t["CIK"], t[name]):
                    if str(c).strip().isdigit():
                        rows.append((f"{day:%Y-%m-%d}", str(s).strip().replace(".", "-"), int(c), n))
                        found += 1
        print(day.date(), rev, found, flush=True)
        time.sleep(15)
    m = pd.DataFrame(rows, columns=["asof", "ticker", "cik", "name"])
    m.to_csv(path, index=False)
    return m


def main():
    m, tickers = cik_map(), [t.replace(".", "-") for t in Panel().tickers]
    m = m[m["ticker"].isin(tickers)]
    print("tickers", len(tickers), "with CIK", m["ticker"].nunique(), "missing", sorted(set(tickers) - set(m["ticker"])))
    multi = m.groupby("ticker")["cik"].nunique()
    print("tickers with several CIKs:", m[m["ticker"].isin(multi[multi > 1].index)].groupby(["ticker", "cik"])["name"].first().to_dict())
    failed = []
    for cik in sorted(m["cik"].unique()):
        f = OUT / "facts" / f"{cik}.json.gz"
        if f.exists():
            continue
        try:
            f.write_bytes(gzip.compress(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")))
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise  # refused or throttled: stop instead of retrying
            failed.append(int(cik))
        time.sleep(0.5)
    print("companies saved", len(list((OUT / "facts").glob("*.gz"))), "no facts for CIKs", failed)


if __name__ == "__main__":
    main()
