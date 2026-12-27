"""Turn reports into prompts: company names, tickers and dates hidden, financial ranks added.

Ranks compare the company with S&P 500 members using only filings public before the entry day.
Usage: python -m qwen.prompts
"""
import re

import numpy as np
import pandas as pd

from fundamentals.features import Fundamentals
from pilot.data import FUTURE, ROOT, Panel

OUT = ROOT / "outputs" / "qwen"
MAX_WORDS, TAIL = 12000, 2000  # as in arXiv 2610.24268
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
SHOW = {"sales_growth_q": "Quarterly sales growth vs last year", "earnings_change_q": "Quarterly profit change vs last year",
        "net_margin": "Net profit margin", "margin_change": "Change in profit margin", "roa": "Return on assets",
        "cash_flow_yield": "Operating cash flow relative to market value", "leverage": "Debt and other liabilities relative to assets",
        "cash_to_assets": "Cash relative to assets", "asset_growth": "Asset growth"}
TASK = """You are a financial analyst. Use only the blocks below. Score the stock's expected return over the days after this \
quarterly report, relative to the market. Start from a neutral score of 0 and adjust once if the evidence justifies it. \
Positive means better than the market, negative means worse. Stay conservative unless the evidence is strong.

[FUNDAMENTALS] percentile rank among S&P 500 companies, 0 = lowest, 100 = highest
{ranks}

[DISCLOSURE] management's discussion from the quarterly report; names and dates are hidden
{text}

Reply with JSON only:
{{"score": number from -1.0 to 1.0, "confidence": number from 0.0 to 1.0, "evidence": ["short evidence 1", "short evidence 2"]}}"""


def mask(text, ticker, name):
    core = re.sub(r"[,.]|\b(inc|corp|corporation|company|co|plc|ltd|the|class [abc])\b", " ", name, flags=re.I).split()
    names = {name, " ".join(core), core[0], *(["JPMorganChase", "JPMorgan"] if ticker == "JPM" else [])}
    for n in sorted((n for n in names if len(n) > 2), key=len, reverse=True):
        text = re.sub(re.escape(n), "[COMPANY]", text, flags=re.I)
    text = re.sub(rf"\b{re.escape(ticker)}\b", "[TICKER]", text)
    text = re.sub(rf"\b({MONTHS})\s+\d{{1,2}}(,\s*\d{{4}})?", "[DATE]", text)
    return re.sub(r"\b(19|20)\d\d\b", "[YEAR]", text)


def shorten(text):
    w = re.findall(r"\S+\s*", text)
    return text if len(w) <= MAX_WORDS else "".join(w[:MAX_WORDS - TAIL]) + "\n[...]\n" + "".join(w[-TAIL:])


def entry_day(p, accepted):
    """First session whose 9:30 New York open comes after the report's release."""
    t = pd.Timestamp(accepted).tz_convert("America/New_York").tz_localize(None)
    return int(np.searchsorted((p.dates + pd.Timedelta(hours=9, minutes=30)).values, t.to_datetime64(), side="right"))


def main():
    p = Panel()
    fund, rows = Fundamentals(p), []
    names = pd.read_csv(OUT.parent / "fundamentals" / "ticker_cik.csv").groupby("ticker")["name"].last()
    ok = p.complete(256, FUTURE) & p.member
    for r in pd.read_json(OUT / "trial_reports.json", dtype=False).itertuples():
        i = entry_day(p, r.acceptanceDateTime)
        cols = np.where(ok[i - 1])[0]
        j = int(np.where(p.tickers == r.ticker)[0][0])
        ranks = fund.features(i, cols, own=(j, pd.Timestamp(r.filingDate))).iloc[list(cols).index(j)]
        lines = "\n".join(f"{label}: {ranks[k] * 100:.0f}" if np.isfinite(ranks[k]) else f"{label}: not available" for k, label in SHOW.items())
        opened = p.x[i, :, 0]
        ret = p.close[i + 4] / opened - 1
        rows.append({"ticker": r.ticker, "accepted_utc": r.acceptanceDateTime, "entry": f"{p.dates[i]:%Y-%m-%d}",
                     "exit": f"{p.dates[i + 4]:%Y-%m-%d}", "open": opened[j], "close5": p.close[i + 4, j], "ret5": ret[j],
                     "ret5_vs_members": ret[j] - np.nanmean(ret[cols]), "words": len(r.text.split()),
                     "prompt": TASK.format(ranks=lines, text=shorten(mask(r.text, r.ticker, names[r.ticker])))})
        print(r.ticker, "released", r.acceptanceDateTime, "-> buy at open", rows[-1]["entry"], "|", lines.replace("\n", "; "))
    pd.DataFrame(rows).to_json(OUT / "trial_prompts.json", orient="records", indent=1)


if __name__ == "__main__":
    main()
