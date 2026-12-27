"""TimesFM 3.0 on weekly dates 2011 to mid-2024. See outputs/tsfm/DECISION_RULE_HISTORY.md.

Usage: python -m tsfm.history run [max_dates] | python -m tsfm.history score
"""
import sys
import time

import numpy as np
import pandas as pd

from pilot.data import FUTURE, TRAIN_END, Panel, rank_corr
from score_validation import block_ci
from tsfm.run import OUT, contexts, load

FOLDER = OUT / "forecasts_history"
START = pd.Timestamp("2011-01-01")


def run(limit=None):
    p = Panel()
    ok = p.complete(256, FUTURE) & p.member
    f = load("timesfm", "mps")
    FOLDER.mkdir(exist_ok=True)
    for i in p.weekly(START, TRAIN_END)[:limit]:
        path = FOLDER / f"{p.dates[i]:%Y-%m-%d}.npz"
        if path.exists():
            continue
        t0, cols = time.time(), np.where(ok[i])[0]
        q = f(contexts(p, i, cols))
        assert q.shape[:2] == (len(cols), FUTURE) and np.isfinite(q).all()
        np.savez(path, quantiles=q, cols=cols)
        print(f"{p.dates[i]:%Y-%m-%d}", len(cols), "stocks", f"{time.time() - t0:.1f}s", flush=True)


def residual(y, X):
    r = lambda v: pd.Series(v).rank().to_numpy()  # noqa: E731
    A = np.column_stack([np.ones(len(y))] + [r(x) for x in X])
    return r(y) - A @ np.linalg.lstsq(A, r(y), rcond=None)[0]


def score():
    p, rows = Panel(), []
    for path in sorted(FOLDER.glob("*.npz")):
        z = np.load(path)
        i, cols = p.dates.get_loc(pd.Timestamp(path.stem)), z["cols"]
        c = p.close[i - 255:i + 1, cols]
        last = c[-1]
        known = {"below_avg_256": -(last - c.mean(0)) / c.std(0), "momentum_12_1": c[-21] / c[-252] - 1,
                 "reversal_1m": -(last / c[-21] - 1), "low_volatility": -np.diff(np.log(c[-61:]), axis=0).std(0)}
        for h in (5, 20):
            pred, act = z["quantiles"][:, h - 1, 4] / last - 1, p.close[i + h, cols] / last - 1
            order = np.argsort(-pred)
            rows.append({"date": pd.Timestamp(path.stem), "horizon": h, "n": len(cols), "ic": rank_corr(pred, act),
                         "ic_from_next_open": rank_corr(pred, p.close[i + h, cols] / p.x[i + 1, cols, 0] - 1),
                         "ic_net_of_known": np.corrcoef(residual(pred, known.values()), residual(act, known.values()))[0, 1],
                         "top_minus_bottom50": act[order[:50]].mean() - act[order[-50:]].mean(),
                         "mae": np.abs(pred - act).mean(), "mae_no_change": np.abs(act).mean(),
                         "direction": ((pred > 0) == (act > 0)).mean(), "share_up": (act > 0).mean(),
                         **{f"ic_{k}": rank_corr(v, act) for k, v in known.items()},
                         **{f"corr_{k}": rank_corr(v, pred) for k, v in known.items()}})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "history_scores_by_date.csv", index=False)
    print(d.drop(columns="date").groupby("horizon").mean().T.round(4).to_string())
    for h, g in d.groupby("horizon"):
        half = len(g) // 2
        for k in ("ic", "ic_from_next_open", "ic_net_of_known", "top_minus_bottom50", "ic_below_avg_256",
                  "ic_momentum_12_1", "ic_reversal_1m", "ic_low_volatility"):
            x = g[k].to_numpy()
            print(f"h{h} {k}: {x.mean():+.4f} 95% {block_ci(x, 13, 0.95).round(4)} halves {x[:half].mean():+.4f}/"
                  f"{x[half:].mean():+.4f} positive {(x > 0).mean():.2f} dates {len(x)}")
    g = d[d["horizon"] == 20]
    print(g.groupby(g["date"].dt.year)[["n", "ic", "ic_net_of_known", "top_minus_bottom50"]].mean().round(4).to_string())
    x, half = g["ic"].to_numpy(), len(g) // 2
    holds = block_ci(x, 13, 0.95)[0] > 0 and x[:half].mean() > 0 and x[half:].mean() > 0
    print("*** 20-session result", "HOLDS" if holds else "DOES NOT HOLD")


if __name__ == "__main__":
    run(int(sys.argv[2]) if len(sys.argv) > 2 else None) if sys.argv[1] == "run" else score()
