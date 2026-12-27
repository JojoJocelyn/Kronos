"""Download 10-Q reports and extract Management's Discussion and Analysis (Part I, Item 2).

The SEC asks for a contact email; set it in SEC_CONTACT, never in code.
Usage: SEC_CONTACT=... uv run --no-sync --with lxml python -m qwen.reports AAPL MSFT ...
"""
import json
import os
import re
import sys
import time

import pandas as pd
from lxml import html

from fundamentals import fetch
from pilot.data import ROOT

OUT = ROOT / "outputs" / "qwen"
fetch.AGENT["User-Agent"] = f"stock-rank-research {os.environ['SEC_CONTACT']}"
START = re.compile(r"^\s*item\s*2\s*[.:\-–—]*\s*management.{0,3}s\s+discussion", re.I)
STOP = re.compile(r"^\s*item\s*(3\s*[.:\-–—]*\s*quantitative|4\s*[.:\-–—]*\s*controls)", re.I)


ELSEWHERE = re.compile(r"^the following (is|section is)? ?.{0,40}management.{0,3}s\s+discussion\s+and\s+analysis", re.I)
AFTER = re.compile(r"^(report of independent registered|consolidated statements? of (income|operations|earnings))", re.I)


def filings(cik):
    """Every 10-Q with its public release time (acceptanceDateTime, UTC)."""
    s = json.loads(fetch.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))["filings"]
    parts = [s["recent"]] + [json.loads(fetch.get("https://data.sec.gov/submissions/" + f["name"])) for f in s["files"]]
    d = pd.concat([pd.DataFrame(x) for x in parts if x["form"]])
    return d[d["form"] == "10-Q"][["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "primaryDocument"]]


def lines(raw):
    """Visible text, one line per block; numeric tables are dropped because the figures are supplied separately."""
    t = html.fromstring(raw)
    for e in t.xpath("//script|//style|//*[local-name()='header'][ancestor::*[contains(@style,'display:none')]]"):
        e.drop_tree()
    for e in t.xpath("//table"):
        text = e.text_content()
        if len(re.findall(r"\d", text)) > 0.15 * max(1, len(re.sub(r"\s", "", text))):
            e.drop_tree()
    for e in t.xpath("//p|//div|//tr|//br|//li|//h1|//h2|//h3|//h4"):
        e.tail = "\n" + (e.tail or "")
        e.text = "\n" + (e.text or "") if e.tag != "br" else e.text
    return [x for x in (re.sub(r"\s+", " ", s).strip() for s in t.text_content().split("\n")) if x]


def mdna(raw):
    """The longest stretch from an Item 2 heading to the next Item 3/4 heading (skips the table of contents)."""
    x = lines(raw)
    joined = [" ".join(x[i:i + 3]) for i in range(len(x))]  # headings are often split over lines
    best = []
    for i in (i for i, s in enumerate(joined) if START.match(s)):
        end = next((j for j in range(i + 1, len(x)) if STOP.match(joined[j])), len(x))
        best = max(best, x[i:end], key=lambda s: sum(map(len, s)))
    if sum(len(s.split()) for s in best) < 500:  # Item 2 only points to pages elsewhere, common at banks
        for i in (i for i, s in enumerate(joined) if ELSEWHERE.match(s)):
            end = next((j for j in range(i + 1, len(x)) if AFTER.match(joined[j]) or STOP.match(joined[j])), len(x))
            best = max(best, x[i:end], key=lambda s: sum(map(len, s)))
    return "\n".join(best)


def main():
    m = pd.read_csv(ROOT / "outputs" / "fundamentals" / "ticker_cik.csv").groupby("ticker")["cik"].last()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in sys.argv[1:]:
        cik = int(m[t])
        f = filings(cik)
        r = f[(f["filingDate"] >= "2024-07-01") & (f["filingDate"] < "2025-05-23")].sort_values("filingDate").iloc[0]
        time.sleep(0.5)
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{r['accessionNumber'].replace('-', '')}/{r['primaryDocument']}"
        text = mdna(fetch.get(url))
        time.sleep(0.5)
        rows.append({"ticker": t, "cik": cik, **r.to_dict(), "url": url, "words": len(text.split()), "text": text})
        print(t, r["filingDate"], r["reportDate"], r["acceptanceDateTime"], "words", len(text.split()), "|", text[:90].replace("\n", " / "),
              "...", text[-80:].replace("\n", " / "))
    pd.DataFrame(rows).to_json(OUT / "trial_reports.json", orient="records", indent=1)


if __name__ == "__main__":
    main()
