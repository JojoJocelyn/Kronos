"""Score run_validation.py forecasts against realized closes and simple baselines (see DECISION_RULE.md)."""
import numpy as np
import pandas as pd

from run_validation import LOOKBACKS, OUT


def corr(a, b):
    """Spearman correlation with average ranks for ties."""
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def partial(a, b, c):
    ab, ac, bc = corr(a, b), corr(a, c), corr(b, c)
    return (ab - ac * bc) / np.sqrt((1 - ac ** 2) * (1 - bc ** 2))


def block_ci(x, block, level, n_boot=10000):
    x = np.asarray(x)
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(x) - block + 1, (n_boot, int(np.ceil(len(x) / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :len(x)]
    return np.quantile(x[idx].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])


def main():
    close = pd.read_csv(OUT / "prices_yahoo.csv", parse_dates=["date"]).pivot(index="date", columns="ticker", values="close")
    per_date, detail = [], []
    for lookback in LOOKBACKS:
        for f in sorted((OUT / "forecasts").glob(f"L{lookback}_????-??-??.npz")):
            z = np.load(f)
            t, day = list(z["tickers"]), pd.Timestamp(f.stem.split("_")[1])
            i, c = close.index.get_loc(day), close[t].to_numpy()
            hist, p0 = c[i - lookback + 1:i + 1], c[i]
            rule = -(p0 - hist.mean(0)) / hist.std(0)
            for h in (5, 20):
                r = z["close_paths"][:, :, h - 1] / p0[:, None] - 1
                pred, act = r.mean(1), c[i + h] / p0 - 1
                ok = np.isfinite(act)
                pred, act, base, r, last = pred[ok], act[ok], rule[ok], r[ok], p0[ok]
                spread = lambda s: act[np.argsort(-s)[:50]].mean() - act[np.argsort(-s)[-50:]].mean()  # noqa: E731
                per_date.append({"date": day, "lookback": lookback, "horizon": h, "n": int(ok.sum()),
                                 "ic_kronos": corr(pred, act), "ic_rule": corr(base, act),
                                 "ic_net_of_rule": partial(pred, act, base), "corr_with_rule": corr(pred, base),
                                 "agree_5v5": corr(r[:, :5].mean(1), r[:, 5:].mean(1)),
                                 "top_minus_bottom50_kronos": spread(pred), "top_minus_bottom50_rule": spread(base),
                                 "mae_kronos": np.abs(pred - act).mean(), "mae_no_change": np.abs(act).mean(),
                                 "direction_kronos": ((pred > 0) == (act > 0)).mean(), "share_up": (act > 0).mean()})
                detail.append(pd.DataFrame({"date": day, "ticker": np.array(t)[ok], "lookback": lookback, "horizon": h,
                                            "last_close": last, "predicted_close": last * (1 + pred),
                                            "actual_close": last * (1 + act), "predicted_return": pred,
                                            "actual_return": act, "rank": pd.Series(-pred).rank(method="first").astype(int)}))
    d = pd.DataFrame(per_date)
    d.to_csv(OUT / "scores_by_date.csv", index=False)
    pd.concat(detail).to_csv(OUT / "predicted_vs_actual.csv", index=False)
    print(d.groupby(["horizon", "lookback"]).mean(numeric_only=True).T.round(4).to_string())
    for (h, lb), g in d.groupby(["horizon", "lookback"]):
        half = len(g) // 2
        for col in ("ic_kronos", "ic_rule", "ic_net_of_rule"):
            lo, hi = block_ci(g[col], {5: 4, 20: 8}[h], 0.975)
            print(f"h{h} L{lb} {col}: {g[col].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] dates={len(g)} sd={g[col].std():.3f} "
                  f"halves {g[col][:half].mean():+.3f}/{g[col][half:].mean():+.3f}")


if __name__ == "__main__":
    main()
