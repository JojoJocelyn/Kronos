"""Does adding company financials improve the LightGBM ranker? See outputs/fundamentals/DECISION_RULE.md.

Usage: python -m fundamentals.walk_forward
"""
import warnings

import numpy as np
import pandas as pd

from fundamentals.features import OUT, Fundamentals
from pilot.data import FUTURE, VAL_END, VAL_START, Panel, rank_corr
from pilot.lgbm import features as price_features
from score_validation import block_ci

from lightgbm import LGBMRegressor, early_stopping  # isort: skip - needs the libomp that torch loads above

warnings.filterwarnings("ignore", message="X does not have valid feature names")
YEARS = range(2014, 2026)


def table(p):
    path = OUT / "table.pkl"
    if path.exists():
        return pd.read_pickle(path)
    ok, fund, out = p.complete(256, FUTURE) & p.member, Fundamentals(p), []
    for i in p.weekly(pd.Timestamp("2010-01-01"), VAL_END):
        cols = np.where(ok[i])[0]
        d = pd.concat([price_features(p, i, cols).add_prefix("p_"), fund.features(i, cols).add_prefix("f_")], axis=1)
        d["i"], d["date"], d["ticker"] = i, p.dates[i], p.tickers[cols]
        for h in (5, 20):
            d[f"ret{h}"] = p.close[i + h, cols] / p.close[i, cols] - 1
            d[f"open{h}"] = p.close[i + h, cols] / p.x[i + 1, cols, 0] - 1
            d[f"y{h}"] = d[f"ret{h}"].rank(pct=True) - 0.5
        out.append(d)
    t = pd.concat(out, ignore_index=True)
    t.to_pickle(path)
    return t


def predict(p, t, cols, h):
    """Each test year is scored by models fitted only on labels that ended before it."""
    end, parts, gain = p.dates[t["i"] + h], [], 0
    for y in YEARS:
        start, stop = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01")
        tr, es, te = t[end < stop], t[(t["date"] >= stop) & (end < start)], t[t["date"].dt.year == y]
        pred = 0
        for seed in range(5):  # settings copied from pilot/lgbm.py
            m = LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=1000, subsample=0.7,
                              subsample_freq=1, colsample_bytree=0.5, reg_lambda=10, random_state=seed, verbose=-1, n_jobs=3)
            m.fit(tr[cols], tr[f"y{h}"], eval_set=[(es[cols], es[f"y{h}"])], callbacks=[early_stopping(100, verbose=False)])
            pred = pred + m.predict(te[cols]) / 5
            gain = gain + pd.Series(m.booster_.feature_importance("gain"), cols)
        parts.append(pd.Series(pred, te.index))
    return pd.concat(parts), gain / gain.sum()


def main():
    p = Panel()
    t = table(p)
    price, fin = [c for c in t if c.startswith("p_")], [c for c in t if c.startswith("f_")]
    seen = t[t["date"].dt.year >= YEARS[0]]
    print("rows", len(t), "test rows", len(seen), "dates", seen["date"].nunique())
    print("share of test rows with each financial number:", seen[fin].notna().mean().round(2).to_dict())
    rows = []
    for h in (5, 20):
        for name, cols in (("prices only", price), ("prices + financials", price + fin), ("financials only", fin)):
            s, gain = predict(p, t, cols, h)
            t[f"{name}|{h}"] = s
            print(f"h{h} {name}: top features", gain.nlargest(8).round(3).to_dict(), flush=True)
            for d, g in t.loc[s.index].groupby("date"):
                q, r = g[f"{name}|{h}"], g[f"ret{h}"]
                o = np.argsort(-q.to_numpy(), kind="stable")
                rows.append({"date": d, "horizon": h, "model": name, "ic": rank_corr(q, r) if q.nunique() > 1 else 0.0,
                             "ic_open": rank_corr(q, g[f"open{h}"]) if q.nunique() > 1 else 0.0,
                             "spread50": r.to_numpy()[o[:50]].mean() - r.to_numpy()[o[-50:]].mean()})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "scores_by_date.csv", index=False)
    t.loc[seen.index, ["date", "ticker", "ret5", "ret20"] + [c for c in t if "|" in c]].to_csv(OUT / "predictions.csv", index=False)
    for h in (5, 20):
        for k in ("ic", "ic_open", "spread50"):
            w = r[r["horizon"] == h].pivot(index="date", columns="model", values=k)
            w["DIFFERENCE"] = w["prices + financials"] - w["prices only"]
            v = w[(w.index >= VAL_START) & (w.index < VAL_END)]
            for c in w:
                print(f"h{h} {k} {c}: {w[c].mean():+.4f} 95% {block_ci(w[c], 13, 0.95).round(4)} dates {len(w)} "
                      f"| {VAL_START:%Y-%m}..{VAL_END:%Y-%m}: {v[c].mean():+.4f} dates {len(v)}")
            if k == "ic":
                print(w.groupby(w.index.year).mean().round(4).to_string())
            if k == "ic" and h == 5:
                helps = block_ci(w["DIFFERENCE"], 13, 0.95)[0] > 0 and v["DIFFERENCE"].mean() > 0
                print("*** financials", "HELP" if helps else "DO NOT CLEARLY HELP")


if __name__ == "__main__":
    main()
