"""TimesFM 3.0, Chronos-3 and Kronos on daily BTC, ETH and ARB. See outputs/tsfm/crypto/DECISION_RULE.md.

Reads the crypto_forecast project's prices and Kronos forecasts; writes nothing there. Usage: python -m tsfm.crypto
"""
import json

import numpy as np
import pandas as pd
import torch

from score_validation import block_ci
from tsfm.run import CONTEXT, CHRONOS, LEVELS, OUT, TIMESFM
from tsfm.score import Z, pinball

CRYPTO = OUT.parents[2] / "crypto_forecast"
FOLDER = OUT / "crypto"
COINS, H = ["BTC", "ETH", "ARB"], 30


def loaders():
    from chronos import Chronos3Pipeline
    from huggingface_hub import snapshot_download
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    c = Chronos3Pipeline.from_pretrained(CHRONOS[0], revision=CHRONOS[1], device_map="cpu")
    t = TimesFM3Evaluator(ModelConfig(checkpoint_path=snapshot_download(TIMESFM[0], revision=TIMESFM[1]),
                                      per_core_batch_size=4, device="cpu"))

    def chronos(x):
        q, _ = c.predict_quantiles([torch.tensor(v, dtype=torch.float32) for v in x], H, LEVELS, trend_differencing=True)
        return np.stack([v.float().numpy().reshape(H, len(LEVELS)) for v in q])
    return {"chronos": chronos, "timesfm": lambda x: np.stack(
        [o.quantiles for o in t.predict_batch([v.astype(np.float32) for v in x], horizon=H, return_quantiles=True)])}


def main():
    torch.set_num_threads(3)
    px = {c: pd.read_parquet(CRYPTO / "data" / "coinbase" / f"{c}-USD_1d.parquet").set_index("close_time")["close"] for c in COINS}
    for s in px.values():
        assert (s.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()
    files = sorted((CRYPTO / "outputs" / "backtest_n100" / "daily" / "forecasts").glob("*.npz"))
    last_close = min(s.index[-1] for s in px.values())
    models, rows = None, []
    for f in [*files, None]:  # None: forecast from the latest close, no outcome yet
        origin = pd.to_datetime(f.stem, format="%Y%m%dT%H%MZ", utc=True) if f else last_close
        x = [px[c].loc[:origin].to_numpy()[-CONTEXT:] for c in COINS]
        q = {}
        for name in ("timesfm", "chronos"):
            path = FOLDER / f"{name}_{origin:%Y-%m-%d}.npy"
            if not path.exists():
                models = models or loaders()
                np.save(path, models[name](x))
            q[name] = np.load(path)
        if f:
            z = np.load(f)
            assert list(z["assets"]) == COINS and np.allclose(z["p0"], [v[-1] for v in x], rtol=1e-5)
            q["kronos"] = np.moveaxis(np.quantile(z["kronos"][..., 3], LEVELS, axis=1), 0, -1)
        for a, coin in enumerate(COINS):
            vol = np.diff(np.log(x[a][-61:])).std()
            q_simple = lambda h: np.exp(vol * np.sqrt(h) * Z) - 1  # noqa: E731
            for h in (7, 30):
                act = px[coin].get(origin + pd.Timedelta(days=h), np.nan) / x[a][-1] - 1
                for name, d in [*((n, v[a, h - 1] / x[a][-1] - 1) for n, v in q.items()), ("simple", q_simple(h))]:
                    rows.append({"origin": origin, "coin": coin, "horizon": h, "model": name, "last_close": x[a][-1],
                                 "predicted_close": x[a][-1] * (1 + d[4]), "low_80": x[a][-1] * (1 + d[0]),
                                 "high_80": x[a][-1] * (1 + d[8]), "actual_close": x[a][-1] * (1 + act),
                                 "abs_error": abs(d[4] - act), "pinball": pinball(d[None], np.array([act])),
                                 "direction": np.nan if name == "simple" or np.isnan(act) else float((d[4] > 0) == (act > 0)),
                                 "up": float(act > 0), "inside_80": float(d[0] <= act <= d[8]), "abs_pred": abs(d[4])})
    r = pd.DataFrame(rows)
    r.to_csv(FOLDER / "predicted_vs_actual.csv", index=False)
    done = r[r["actual_close"].notna()]
    print("dates per horizon", done.groupby("horizon")["origin"].nunique().to_dict(), done["origin"].min(), done["origin"].max())
    cols = ["abs_error", "direction", "up", "inside_80", "pinball", "abs_pred"]
    print(done.groupby(["horizon", "model"])[cols].mean().round(4).to_string())
    print(done.groupby(["horizon", "coin", "model"])[cols[:4]].mean().round(4).to_string())
    for h, b in ((7, 4), (30, 8)):
        w = done[done["horizon"] == h].groupby(["origin", "model"])[["abs_error", "pinball"]].mean().unstack()
        for name in ("timesfm", "chronos", "kronos"):
            for k in ("abs_error", "pinball"):
                v = (w[k][name] - w[k]["simple"]).to_numpy()
                lo, hi = block_ci(v, b, 0.95)
                print(f"h{h} {name} {k} minus baseline: {v.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
                      f"{'BETTER' if hi < 0 else 'WORSE' if lo > 0 else 'no clear difference'}")
    print(r[r["origin"] == last_close][["coin", "horizon", "model", "last_close", "predicted_close", "low_80", "high_80"]].round(4).to_string(index=False))
    e = done[(done["horizon"] == 7)]
    print(e[e["origin"] == e["origin"].max()][["origin", "coin", "model", "last_close", "predicted_close", "actual_close"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
