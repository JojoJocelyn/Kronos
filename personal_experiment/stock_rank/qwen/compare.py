"""Does Qwen3-8B use the report text? See outputs/qwen/DECISION_RULE_60.md.

SEC_CONTACT=... uv run --no-sync --with lxml python -m qwen.compare prepare
.venv-qwen/bin/python -m qwen.compare run          (resumable)
.venv/bin/python -m qwen.compare score
"""
import json
import re
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs" / "qwen"
N, SEED, WINDOW, TRIAL = 60, 20261226, ("2024-10-15", "2024-11-20"), {"AAPL", "JPM", "WMT", "XOM", "PFE"}
HEAD = """You are a skeptical financial analyst. Below is information from one company's quarterly report. Names and dates are hidden.

"""
TASK = """

Task: predict whether this stock will beat or lag the average S&P 500 stock over the next five trading days.
About half of all companies lag, so use negative scores as readily as positive ones. Use the full scale and any whole \
number, not only round ones. Management usually sounds optimistic, so look for real changes in demand, margins, costs, guidance and risks.
{rule}
Reply with JSON only: {{"evidence": ["...", "..."], "score": whole number from -100 (strongly lag) to 100 (strongly beat)}}"""
QUOTE = "For evidence, copy two exact phrases of 5 to 20 words from the report text: the ones that matter most, good or bad."
RANK = "For evidence, name the two ranks that matter most, good or bad."


def prepare():
    import numpy as np
    import pandas as pd

    from fundamentals.features import Fundamentals
    from pilot.data import FUTURE, Panel
    from qwen.prompts import SHOW, entry_day, mask, shorten
    from qwen.reports import fetch, filings, mdna

    p = Panel()
    ok, fund = p.complete(256, FUTURE) & p.member, Fundamentals(p)
    m = pd.read_csv(OUT.parent / "fundamentals" / "ticker_cik.csv").groupby("ticker")[["cik", "name"]].last()
    pool = sorted(set(p.tickers[ok[p.dates.get_loc(pd.Timestamp("2024-10-15"))]]) - TRIAL)
    rows, skipped = [], []
    for t in np.random.default_rng(SEED).permutation(pool):
        key = t.replace(".", "-")
        if len(rows) == N:
            break
        if key not in m.index:
            skipped.append((t, "no CIK"))
            continue
        f = filings(int(m.loc[key, "cik"]))
        f = f[(f["filingDate"] >= WINDOW[0]) & (f["filingDate"] <= WINDOW[1])]
        time.sleep(0.3)
        if f.empty:
            skipped.append((t, "no 10-Q in window"))
            continue
        r = f.iloc[0]
        url = f"https://www.sec.gov/Archives/edgar/data/{m.loc[key, 'cik']}/{r['accessionNumber'].replace('-', '')}/{r['primaryDocument']}"
        text = mdna(fetch.get(url))
        time.sleep(0.3)
        i = entry_day(p, r["acceptanceDateTime"])
        cols = np.where(ok[i - 1])[0]
        j = int(np.where(p.tickers == t)[0][0])
        if len(text.split()) < 1000 or j not in cols:
            skipped.append((t, f"{len(text.split())} words extracted"))
            continue
        k = fund.features(i, cols, own=(j, pd.Timestamp(r["filingDate"]))).iloc[list(cols).index(j)]
        ranks = "\n".join(f"{label}: {k[c] * 100:.0f}" if np.isfinite(k[c]) else f"{label}: not available" for c, label in SHOW.items())
        ret = p.close[i + 4] / p.x[i, :, 0] - 1
        rows.append({"ticker": t, "accepted": r["acceptanceDateTime"], "entry": f"{p.dates[i]:%Y-%m-%d}", "exit": f"{p.dates[i + 4]:%Y-%m-%d}",
                     "open": p.x[i, j, 0], "close5": p.close[i + 4, j], "ret5": ret[j], "excess": ret[j] - np.nanmean(ret[cols]),
                     "words": len(text.split()), "text": shorten(mask(text, t, m.loc[key, "name"])), "ranks": ranks})
        print(len(rows), t, r["filingDate"], len(text.split()), flush=True)
    (OUT / "compare_inputs.json").write_text(json.dumps(rows, indent=1))
    print("skipped", skipped)


def run():
    from huggingface_hub import snapshot_download
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    from qwen.run import MODEL

    model, tok = load(snapshot_download(MODEL[0], revision=MODEL[1]))
    path = OUT / "compare_answers.jsonl"
    done = {json.loads(x)["ticker"] for x in path.read_text().splitlines()} if path.exists() else set()

    def ids(body):
        return tok.apply_chat_template([{"role": "user", "content": HEAD + body}], add_generation_prompt=True, enable_thinking=False)

    def ask(tokens, cache, have):
        """Answer; the first `have` tokens are already in the cache. Leaves only the prompt's tokens cached."""
        text = ""
        for x in stream_generate(model, tok, tokens[have:], max_tokens=300, prompt_cache=cache):
            text += x.text
        return text

    for r in json.loads((OUT / "compare_inputs.json").read_text()):
        if r["ticker"] in done:
            continue
        t0, block = time.time(), "[REPORT TEXT]\n" + r["text"]
        ranks = "[RANKS] percentile among S&P 500 companies, 0 = lowest, 100 = highest\n" + r["ranks"]
        a = {"ranks": ask(ids(ranks + TASK.format(rule=RANK)), make_prompt_cache(model), 0)}
        one, two = ids(block + TASK.format(rule=QUOTE)), ids(block + "\n\n" + ranks + TASK.format(rule=QUOTE))
        cache = make_prompt_cache(model)
        a["text"] = ask(one, cache, 0)
        same = next(i for i, (x, y) in enumerate(zip(one, two)) if x != y)
        trim_prompt_cache(cache, cache[0].offset - same)
        assert cache[0].offset == same
        a["both"] = ask(two, cache, same)
        with open(path, "a") as f:
            f.write(json.dumps({"ticker": r["ticker"], "tokens": len(two), "seconds": round(time.time() - t0, 1), **a}) + "\n")
        print(r["ticker"], len(two), f"{time.time() - t0:.0f}s", {k: parse(v)[0] for k, v in a.items()}, flush=True)


def parse(raw):
    """(score, evidence); score None when the answer is not valid."""
    try:
        d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        s = float(d["score"])
        return (s if -100 <= s <= 100 else None), [str(e) for e in d["evidence"]]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None, []


def quoted(evidence, text):
    norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))  # noqa: E731
    return any(len(norm(e).split()) >= 5 and norm(e) in norm(text) for e in evidence)


def score():
    import numpy as np
    import pandas as pd

    from pilot.data import rank_corr

    inputs = {r["ticker"]: r for r in json.loads((OUT / "compare_inputs.json").read_text())}
    d = pd.DataFrame([json.loads(x) for x in (OUT / "compare_answers.jsonl").read_text().splitlines()])
    for k in ("ranks", "text", "both"):
        d[f"s_{k}"] = [parse(x)[0] for x in d[k]]
        d[f"q_{k}"] = [quoted(parse(x)[1], inputs[t]["text"]) for t, x in zip(d["ticker"], d[k])]
    for c in ("entry", "exit", "open", "close5", "ret5", "excess", "words"):
        d[c] = [inputs[t][c] for t in d["ticker"]]
    d.to_csv(OUT / "compare_scores.csv", index=False)
    print("reports", len(d), "seconds per report", round(d["seconds"].mean(), 1), "total min", round(d["seconds"].sum() / 60))
    for k in ("ranks", "text", "both"):
        g = d[d[f"s_{k}"].notna()]
        s = g[f"s_{k}"]
        print(f"{k}: valid {len(s)} different scores {s.nunique()} positive {(s > 0).mean():.2f} negative {(s < 0).mean():.2f} mean {s.mean():.0f} "
              f"sd {s.std():.0f} real quote {g[f'q_{k}'].mean():.2f} | corr with 5-session excess return {rank_corr(s, g['excess']):+.2f} "
              f"direction right {((s > 0) == (g['excess'] > 0)).mean():.2f}; common {s.value_counts().head(5).to_dict()}")
    v = d.dropna(subset=["s_ranks", "s_text", "s_both"])
    print("agreement: both~ranks %.2f both~text %.2f text~ranks %.2f" % tuple(rank_corr(v[a], v[b]) for a, b in
          (("s_both", "s_ranks"), ("s_both", "s_text"), ("s_text", "s_ranks"))), "| both differs from ranks in", round((v["s_both"] != v["s_ranks"]).mean(), 2))
    s = d["s_text"].dropna()
    ok = s.nunique() >= 10 and max((s > 0).mean(), (s < 0).mean()) <= 0.8 and d.loc[s.index, "q_text"].mean() >= 0.7
    print("***", "WORTH A LARGER RUN" if ok and len(d) == N else "NOT WORTH A LARGER RUN" if len(d) == N else "INCOMPLETE")


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "score": score}[sys.argv[1]]()
