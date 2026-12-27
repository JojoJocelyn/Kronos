"""Point-in-time company financials from SEC company facts.

Each 10-Q/10-K gives one snapshot, built only from numbers filed on or before that filing's date. A weekly close uses
the latest snapshot filed strictly before it, because filings can arrive after the close.
"""
import gzip
import json

import numpy as np
import pandas as pd

from pilot.data import ROOT

OUT = ROOT / "outputs" / "fundamentals"
STALE = 200  # days after which a snapshot is treated as missing
FLOWS = {
    "rev": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense", "SalesRevenueGoodsNet"],
    "ni": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "gp": ["GrossProfit"],
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]}
STOCKS = {"assets": ["Assets"], "liab": ["Liabilities"],
          "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
          "cash": ["CashAndCashEquivalentsAtCarryingValue",
                   "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]}
DAY = np.timedelta64(1, "D")


def near(facts, end, lo, hi, tol=10):
    """Value of the period ending within tol days of end and lasting lo..hi days; the longest one if several."""
    c = [((e - s) / DAY, v) for (s, e), v in facts.items() if abs((e - end) / DAY) <= tol and lo <= (e - s) / DAY <= hi]
    return max(c)[1] if c else np.nan


def quarter(facts, end):
    q = near(facts, end, 75, 120)
    return q if np.isfinite(q) else near(facts, end, 340, 385) - near(facts, end - 91 * DAY, 240, 290, 20)


def ttm(facts, end):
    """Trailing year: the full-year figure, or last full year + this year to date - same part of last year."""
    year = near(facts, end, 340, 385)
    if np.isfinite(year):
        return year
    ytd = [(s, e) for s, e in facts if abs((e - end) / DAY) <= 10 and (e - s) / DAY < 340]
    if not ytd:
        return np.nan
    s, e = min(ytd)
    n = (e - s) / DAY
    return near(facts, s, 340, 385) + facts[s, e] - near(facts, e - 365 * DAY, n - 12, n + 12)


def snapshots(raw):
    """raw: SEC companyfacts JSON -> one row per filing date."""
    gaap, rows = raw["facts"].get("us-gaap", {}), []
    for name, tags in {**FLOWS, **STOCKS}.items():
        for k, tag in enumerate(tags):
            for unit, facts in gaap.get(tag, {}).get("units", {}).items():
                if unit in ("USD", "shares"):
                    rows += [(x["filed"], name, k, x.get("start", x["end"]), x["end"], x["val"])
                             for x in facts if x["form"].startswith(("10-Q", "10-K"))]
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows, columns=["filed", "name", "k", "start", "end", "val"])
    for c in ("filed", "start", "end"):
        d[c] = pd.to_datetime(d[c])
    known, out = {n: {} for n in (*FLOWS, *STOCKS)}, []
    for filed, g in d.sort_values(["filed", "end"], kind="stable").groupby("filed"):
        for r in g.itertuples():
            known[r.name][(r.k, r.start.to_datetime64(), r.end.to_datetime64())] = r.val
        ends = [e for (_, _, e) in known["ni"]]
        if not ends:
            continue
        end = max(ends)
        row = {"filed": filed, "end": end}
        for n in known:
            recent = {key: v for key, v in known[n].items() if key[2] > end - 1200 * DAY}
            last = {}
            for (k, _, e) in recent:
                last[k] = max(last.get(k, e), e)
            order = sorted(last, key=lambda k: (-(last[k] - end).astype("timedelta64[D]").astype(int), k))
            facts = {}
            for k in reversed(order):  # the tag in current use wins, others fill gaps
                facts.update({(s, e): v for (kk, s, e), v in recent.items() if kk == k})
            for label, e in (("", end), ("_py", end - 365 * DAY)):
                if n in STOCKS:
                    row[n + label] = near(facts, e, 0, 0)
                elif n == "shares":
                    row[n + label] = quarter_or_year(facts, e)
                else:
                    row[f"{n}_q{label}"], row[f"{n}_ttm{label}"] = quarter(facts, e), ttm(facts, e)
        out.append(row)
    s = pd.DataFrame(out)
    s["liab"] = s["liab"].fillna(s["assets"] - s["equity"])
    change = (s["ni_q"] - s["ni_q_py"]).where(~s["end"].duplicated())
    s["surprise"] = (s["ni_q"] - s["ni_q_py"]) / change.rolling(8, min_periods=4).std()
    return s


def quarter_or_year(facts, end):
    """Average share count: never subtract periods, take the shortest one available."""
    q = near(facts, end, 75, 120)
    return q if np.isfinite(q) else near(facts, end, 75, 385)


class Fundamentals:
    def __init__(self, p):
        m = pd.read_csv(OUT / "ticker_cik.csv", parse_dates=["asof"])
        self.map = {t: g.sort_values("asof") for t, g in m.groupby("ticker")}
        sp = pd.read_csv(OUT / "splits.csv", parse_dates=["date"])
        self.splits = {t: g for t, g in sp.groupby("ticker")}
        self.p, cache = p, OUT / "snapshots.pkl"
        if not cache.exists():
            s = {int(f.name.split(".")[0]): snapshots(json.loads(gzip.decompress(f.read_bytes())))
                 for f in sorted((OUT / "facts").glob("*.gz"))}
            pd.to_pickle(s, cache)
        self.snap = pd.read_pickle(cache)

    def raw(self, i, cols, own=None):
        """Latest snapshot filed strictly before day i, with market value at that day's close.

        own=(column, filing date) uses that exact filing for one company, for scoring a report right after its release;
        market values then use the close of day i-1.
        """
        day, rows = self.p.dates[i], []
        for j in cols:
            t, row = self.p.tickers[j], {}
            m = self.map.get(t.replace(".", "-"))
            if m is not None:
                past = m[m["asof"] <= day]
                s = self.snap.get(int((past.iloc[-1] if len(past) else m.iloc[0])["cik"]))
                if s is not None and len(s):
                    k = s["filed"].searchsorted(day) - 1  # filed < day
                    if own and own[0] == j:
                        k = s["filed"].searchsorted(own[1], side="right") - 1
                    if k >= 0 and (day - s["filed"].iloc[k]).days <= STALE:
                        row = s.iloc[k].to_dict()
                        sp = self.splits.get(t)
                        ratio = sp[sp["date"] > row["filed"]]["ratio"].prod() if sp is not None else 1.0
                        cap = row["shares"] * ratio * self.p.close[i - 1 if own else i, j]
                        row["mktcap"] = cap if 5e8 < cap < 6e12 else np.nan  # outside this: a unit error in the filing
                        row["days"] = (day - row["filed"]).days
            rows.append(row)
        base = ["filed", "end", "mktcap", "days", "surprise", "assets", "assets_py", "equity", "liab", "cash", "shares", "shares_py",
                *(f"{n}_{w}{y}" for n in ("rev", "ni", "cfo", "gp") for w in ("q", "ttm") for y in ("", "_py"))]
        return pd.DataFrame(rows).reindex(columns=base)

    def features(self, i, cols, own=None):
        r = self.raw(i, cols, own)
        cap, assets, pos = r["mktcap"], r["assets"].where(r["assets"] > 0), lambda s: s.where(s > 0)
        f = pd.DataFrame({
            "earnings_yield": r["ni_ttm"] / cap, "sales_yield": r["rev_ttm"] / cap, "book_to_market": r["equity"] / cap,
            "cash_flow_yield": r["cfo_ttm"] / cap, "log_mktcap": np.log(cap), "roa": r["ni_ttm"] / assets,
            "net_margin": r["ni_ttm"] / pos(r["rev_ttm"]), "gross_profit_to_assets": r["gp_ttm"] / assets,
            "margin_change": r["ni_q"] / pos(r["rev_q"]) - r["ni_q_py"] / pos(r["rev_q_py"]),
            "sales_growth_q": r["rev_q"] / pos(r["rev_q_py"]) - 1, "sales_growth_ttm": r["rev_ttm"] / pos(r["rev_ttm_py"]) - 1,
            "earnings_change_q": (r["ni_q"] - r["ni_q_py"]) / cap, "earnings_surprise": r["surprise"],
            "accruals": (r["ni_ttm"] - r["cfo_ttm"]) / assets, "leverage": r["liab"] / assets, "cash_to_assets": r["cash"] / assets,
            "asset_growth": r["assets"] / pos(r["assets_py"]) - 1, "share_growth": r["shares"] / pos(r["shares_py"]) - 1,
            "days_since_filing": r["days"]}).astype(float)
        return f.replace([np.inf, -np.inf], np.nan).rank(pct=True)
