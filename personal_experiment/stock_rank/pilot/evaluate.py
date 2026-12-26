"""Compare fine-tuned and zero-shot Kronos on the validation year (90-day history, 10 paths). See DECISION_RULE.md."""
import numpy as np
import pandas as pd
import torch

from pilot.data import CFG, FUTURE, HISTORY, OUT, VAL_END, VAL_START, Panel, rank_corr
from score_validation import block_ci, partial
from src.inference import sampler as s

N_PATHS, BATCH = 10, 40


def forecast(name, state, p, ok, origins, device):
    folder = OUT / "forecasts"
    folder.mkdir(exist_ok=True)
    tokenizer, model = s.load_model(CFG["model"], device)
    if state is not None:
        model.load_state_dict(state)
    sm = CFG["sampling"]
    for i in origins:
        day = f"{p.dates[i]:%Y-%m-%d}"
        path = folder / f"{name}_{day}.npz"
        if path.exists():
            continue
        cols, out = np.where(ok[i])[0], []
        for j in range(0, len(cols), BATCH):
            b = cols[j:j + BATCH]
            ctx = [pd.DataFrame(p.x[i - HISTORY + 1:i + 1, c], columns=s.FEATURES).assign(date=p.dates[i - HISTORY + 1:i + 1])
                   for c in b]
            paths, _ = s.sample_paths(tokenizer, model, ctx, [p.tickers[c] for c in b], p.dates[i + 1:i + FUTURE + 1], day,
                                      N_PATHS, sm["seed"], device, T=sm["T"], top_k=sm["top_k"], top_p=sm["top_p"])
            out.append(paths[..., 3])
        np.savez(folder / f"tmp_{name}.npz", close_paths=np.concatenate(out), cols=cols)
        (folder / f"tmp_{name}.npz").rename(path)
        print(name, day, len(cols), flush=True)


def main():
    p = Panel()
    ok = p.complete(256, FUTURE) & p.member  # same stocks as the LightGBM check
    origins = p.weekly(VAL_START, VAL_END)
    device = s.pick_device()
    forecast("zeroshot", None, p, ok, origins, device)
    forecast("finetuned", torch.load(OUT / "pilot_best.pt", weights_only=True), p, ok, origins, device)

    lgbm = pd.read_csv(OUT / "lgbm_validation.csv", parse_dates=["date"]).set_index(["date", "ticker"])["score"]
    rows, detail = [], []
    for i in origins:
        for name in ("zeroshot", "finetuned"):
            z = np.load(OUT / "forecasts" / f"{name}_{p.dates[i]:%Y-%m-%d}.npz")
            cols, last = z["cols"], p.close[i, z["cols"]]
            hist = p.close[i - HISTORY + 1:i + 1, cols]
            rule = -(last - hist.mean(0)) / hist.std(0)
            for h in (5, 20):
                r = z["close_paths"][:, :, h - 1] / last[:, None] - 1
                pred, act = r.mean(1), p.close[i + h, cols] / last - 1
                lo, hi = r.min(1), r.max(1)
                rows.append({"date": p.dates[i], "model": name, "horizon": h, "ic": rank_corr(pred, act),
                             "ic_rule": rank_corr(rule, act), "ic_net_of_rule": partial(pred, act, rule),
                             "corr_with_rule": rank_corr(pred, rule), "mae": np.abs(pred - act).mean(),
                             "mae_no_change": np.abs(act).mean(), "mean_abs_pred": np.abs(pred).mean(),
                             "direction": ((pred > 0) == (act > 0)).mean(), "share_up": (act > 0).mean(),
                             "actual_inside_10_paths": ((act >= lo) & (act <= hi)).mean(),
                             "agree_5v5": rank_corr(r[:, :5].mean(1), r[:, 5:].mean(1)),
                             "corr_with_lgbm": rank_corr(pred, lgbm.loc[p.dates[i]].loc[p.tickers[cols]].to_numpy())})
                detail.append(pd.DataFrame({"date": p.dates[i], "ticker": p.tickers[cols], "model": name, "horizon": h,
                                            "last_close": last, "predicted_close": last * (1 + pred),
                                            "actual_close": last * (1 + act), "predicted_return": pred, "actual_return": act}))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "scores_by_date.csv", index=False)
    pd.concat(detail).to_csv(OUT / "predicted_vs_actual.csv", index=False)
    print(d.groupby(["horizon", "model"]).mean(numeric_only=True).T.round(4).to_string())
    for h, block in ((5, 4), (20, 8)):
        w = d[d["horizon"] == h].pivot(index="date", columns="model")
        for name in ("zeroshot", "finetuned"):
            for k in ("ic", "ic_net_of_rule"):
                x = w[k][name].to_numpy()
                print(f"h{h} {name} {k}: {x.mean():+.4f} 90% {block_ci(x, block, 0.9).round(4)} "
                      f"halves {x[:24].mean():+.3f}/{x[24:].mean():+.3f}")
        x = (w["ic"]["finetuned"] - w["ic"]["zeroshot"]).to_numpy()
        print(f"h{h} finetuned - zeroshot ic: {x.mean():+.4f} 90% {block_ci(x, block, 0.9).round(4)}")
        print(f"h{h} finetuned mae / no-change mae: {w['mae']['finetuned'].mean() / w['mae_no_change']['finetuned'].mean():.3f}")


if __name__ == "__main__":
    main()
