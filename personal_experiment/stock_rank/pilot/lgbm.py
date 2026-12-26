"""Step 1: can a small standard model rank stocks from past prices at all? Settings fixed in advance."""
import warnings

import numpy as np
import pandas as pd

from pilot.data import FUTURE, OUT, TRAIN_END, VAL_END, VAL_START, Panel, rank_corr

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def features(p, i, cols):
    c = p.close[i - 255:i + 1, cols]
    v = p.x[i - 255:i + 1, cols, 5]
    logret = np.diff(np.log(c), axis=0)
    f = {f"ret{n}": c[-1] / c[-1 - n] - 1 for n in (1, 5, 20, 60, 120, 250)}
    f["mom_12_1"] = c[-21] / c[-252] - 1
    f |= {f"z{n}": (c[-1] - c[-n:].mean(0)) / c[-n:].std(0) for n in (20, 64, 90, 128, 256)}
    f |= {f"vol{n}": logret[-n:].std(0) for n in (20, 60, 250)}
    f |= {"from_high": c[-1] / c.max(0) - 1, "from_low": c[-1] / c.min(0) - 1,
          "turnover_ratio": np.log(v[-5:].mean(0) / v[-60:].mean(0)), "log_turnover": np.log(v[-60:].mean(0)),
          "max_ret20": logret[-20:].max(0)}
    return pd.DataFrame(f).rank(pct=True)


def main():
    from lightgbm import LGBMRegressor, early_stopping

    p = Panel()
    ok = p.complete(256, FUTURE) & p.member
    def build(origins):
        X, y, d, r, t = [], [], [], [], []
        for i in origins:
            cols = np.where(ok[i])[0]
            ret = p.close[i + 5, cols] / p.close[i, cols] - 1
            X.append(features(p, i, cols)); y.append(pd.Series(ret).rank(pct=True) - 0.5)
            r.append(ret); d.append(np.full(len(cols), i)); t.append(p.tickers[cols])
        return pd.concat(X), pd.concat(y), np.concatenate(d), np.concatenate(r), np.concatenate(t)

    stop = pd.Timestamp("2023-01-01")
    tr, es = build(p.weekly(pd.Timestamp("2010-01-01"), stop)), build(p.weekly(stop, TRAIN_END))
    va = build(p.weekly(VAL_START, VAL_END))
    print("rows train/stop/validation:", len(tr[1]), len(es[1]), len(va[1]))
    preds = []
    for seed in range(5):
        m = LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=1000, subsample=0.7,
                          subsample_freq=1, colsample_bytree=0.5, reg_lambda=10, random_state=seed, verbose=-1)
        m.fit(tr[0], tr[1], eval_set=[(es[0], es[1])], callbacks=[early_stopping(100, verbose=False)])
        preds.append(m.predict(va[0]))
        print("seed", seed, "trees", m.best_iteration_)
    pd.DataFrame({"date": p.dates[va[2]], "ticker": va[4], "score": np.mean(preds, axis=0), "actual_return": va[3]}
                 ).to_csv(OUT / "lgbm_validation.csv", index=False)
    print("top features:", pd.Series(m.booster_.feature_importance("gain"), va[0].columns).nlargest(6).round(0).to_dict())
    for name, s in (("early-stop period", es),):
        q = m.predict(s[0]); print(name, "RankIC", round(np.mean([rank_corr(q[s[2] == i], s[3][s[2] == i]) for i in np.unique(s[2])]), 4))
    ic = np.array([rank_corr(np.mean(preds, 0)[va[2] == i], va[3][va[2] == i]) for i in np.unique(va[2])])
    from score_validation import block_ci
    print(f"validation RankIC {ic.mean():+.4f} 90% interval {block_ci(ic, 4, 0.90).round(4)} dates {len(ic)}")


if __name__ == "__main__":
    main()
