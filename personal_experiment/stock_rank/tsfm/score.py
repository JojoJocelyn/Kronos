"""Score saved TimesFM 3.0 / Chronos-3 forecasts. See outputs/tsfm/DECISION_RULE.md. Usage: python -m tsfm.score"""
import numpy as np
import pandas as pd

from pilot.data import OUT as PILOT_OUT, Panel, rank_corr
from score_validation import block_ci, partial
from tsfm.run import LEVELS, OUT

Z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0, 0.2533, 0.5244, 0.8416, 1.2816])  # normal deciles
CLEAN_START = pd.Timestamp("2025-01-15")  # Chronos-3 training cutoff


def pinball(q, y):
    d = y[:, None] - q
    t = np.array(LEVELS)
    return np.maximum(t * d, (t - 1) * d).mean()


def main():
    p = Panel()
    rows, detail = [], []
    for f in sorted((OUT / "forecasts").glob("*.npz")):
        name, scale, day = f.stem.split("_")
        z = np.load(f)
        i, cols = p.dates.get_loc(pd.Timestamp(day)), z["cols"]
        last, hist = p.close[i, cols], p.close[i - 255:i + 1, cols]
        vol = np.diff(np.log(hist[-61:]), axis=0).std(0)
        rule = -(last - hist.mean(0)) / hist.std(0)
        for h in (5, 20):
            q = z["quantiles"][:, h - 1] / last[:, None] - 1
            pred, act = q[:, 4], p.close[i + h, cols] / last - 1
            from_open = p.close[i + h, cols] / p.x[i + 1, cols, 0] - 1
            simple = np.exp(vol[:, None] * np.sqrt(h) * Z) - 1
            order = np.argsort(-pred)
            rows.append({"model": name, "input": scale, "date": pd.Timestamp(day), "horizon": h, "n": len(cols),
                         "ic": rank_corr(pred, act), "ic_from_next_open": rank_corr(pred, from_open),
                         "ic_net_of_rule": partial(pred, act, rule), "corr_with_rule": rank_corr(pred, rule),
                         "top_minus_bottom50": act[order[:50]].mean() - act[order[-50:]].mean(),
                         "mae": np.abs(pred - act).mean(), "mae_no_change": np.abs(act).mean(),
                         "mean_abs_pred": np.abs(pred).mean(),
                         "direction": ((pred > 0) == (act > 0)).mean(), "share_up": (act > 0).mean(),
                         "inside_80": ((act >= q[:, 0]) & (act <= q[:, 8])).mean(),
                         "inside_80_simple": ((act >= simple[:, 0]) & (act <= simple[:, 8])).mean(),
                         "pinball": pinball(q, act), "pinball_simple": pinball(simple, act),
                         "vol_ic": rank_corr(q[:, 8] - q[:, 0], np.abs(act)), "vol_ic_simple": rank_corr(vol, np.abs(act))})
            detail.append(pd.DataFrame({"model": name, "input": scale, "date": day, "ticker": p.tickers[cols], "horizon": h,
                                        "last_close": last, "predicted_close": last * (1 + pred),
                                        "actual_close": last * (1 + act), "predicted_return": pred, "actual_return": act}))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "scores_by_date.csv", index=False)
    pd.concat(detail).to_csv(OUT / "predicted_vs_actual.csv", index=False)
    print(d.drop(columns="date").groupby(["horizon", "input", "model"]).mean().T.round(4).to_string())
    for (h, scale, name), g in d.groupby(["horizon", "input", "model"]):
        g, b = g.sort_values("date"), {5: 4, 20: 8}[h]
        late = g[g["date"] > CLEAN_START]["ic"]
        for k in ("ic", "ic_from_next_open", "ic_net_of_rule", "top_minus_bottom50"):
            print(f"h{h} {name} {scale} {k}: {g[k].mean():+.4f} 97.5% {block_ci(g[k], b, 0.975).round(4)} "
                  f"90% {block_ci(g[k], b, 0.90).round(4)} dates {len(g)}")
        print(f"h{h} {name} {scale} ic after 2025-01-15: {late.mean():+.4f} dates {len(late)}")
        for k in ("pinball", "vol_ic"):
            x = (g[k] - g[k + "_simple"]).to_numpy()
            print(f"h{h} {name} {scale} {k} minus simple volatility: {x.mean():+.5f} 90% {block_ci(x, b, 0.90).round(5)}")
        if h == 5 and scale == "price" and len(g) == 48:
            ok = block_ci(g["ic"], b, 0.975)[0] > 0 and late.mean() > 0
            print(f"*** {name}: {'PASS' if ok else 'FAIL'}")
    k = pd.read_csv(PILOT_OUT / "scores_by_date.csv")
    print(k[k["horizon"] == 5].groupby("model")[["ic", "mae", "direction"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
