"""Forecast the 48 validation dates with TimesFM 3.0 or Chronos-3, from closing prices only.

One model call per date, so every series in a call ends at the same day and nothing later is visible.
Outcomes are never read here. Usage: python -m tsfm.run {timesfm,chronos} {price,log} [max_dates]
"""
import os
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # public weights; ignore stale local HF tokens

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pilot.data import FUTURE, OUT as PILOT_OUT, VAL_END, VAL_START, Panel  # noqa: E402

OUT = PILOT_OUT.parent / "tsfm"
CONTEXT = 512
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHRONOS = ("amazon/chronos-3-base", "b65dbfd2bd25406babf520e5da5a13a5e94beca2")
TIMESFM = ("google/timesfm-3.0-pytorch", "297aa8f81ab7e152fa70c00de64e2da596d50572")


def load(name, device):
    """Returns f(list of 1-d arrays) -> [series, step, decile]. Package defaults otherwise."""
    if name == "chronos":
        from chronos import Chronos3Pipeline

        pipe = Chronos3Pipeline.from_pretrained(CHRONOS[0], revision=CHRONOS[1], device_map=device)

        def f(series):
            q, _ = pipe.predict_quantiles([torch.tensor(x, dtype=torch.float32) for x in series], FUTURE, LEVELS,
                                          trend_differencing=True)  # as predict_df does for daily data
            return np.stack([v.float().cpu().numpy().reshape(FUTURE, len(LEVELS)) for v in q])
        return f
    from huggingface_hub import snapshot_download
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    path = snapshot_download(TIMESFM[0], revision=TIMESFM[1])
    model = TimesFM3Evaluator(ModelConfig(checkpoint_path=path, per_core_batch_size=32, device=device))
    return lambda series: np.stack([o.quantiles for o in model.predict_batch(
        [x.astype(np.float32) for x in series], horizon=FUTURE, return_quantiles=True)])


def contexts(p, i, cols):
    """Up to 512 closes ending at day i, cut at the most recent missing bar."""
    out = []
    for c in cols:
        x = p.close[max(0, i - CONTEXT + 1):i + 1, c]
        gaps = np.where(~np.isfinite(x))[0]
        out.append(x[gaps[-1] + 1:] if len(gaps) else x)
    return out


def main():
    name, scale = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    p = Panel()
    ok = p.complete(256, FUTURE) & p.member  # same stocks as the Kronos pilot and LightGBM check
    # Chronos-3 uses float64 internally, which Apple GPUs lack
    f = load(name, "mps" if name == "timesfm" and torch.backends.mps.is_available() else "cpu")
    (OUT / "forecasts").mkdir(parents=True, exist_ok=True)
    for i in p.weekly(VAL_START, VAL_END)[:limit]:
        path = OUT / "forecasts" / f"{name}_{scale}_{p.dates[i]:%Y-%m-%d}.npz"
        if path.exists():
            continue
        t0, cols = time.time(), np.where(ok[i])[0]
        x = contexts(p, i, cols)
        q = f([np.log(v) for v in x] if scale == "log" else x)
        q = np.exp(q) if scale == "log" else q
        assert q.shape == (len(cols), FUTURE, len(LEVELS)) and np.isfinite(q).all()
        np.savez(path, quantiles=q, cols=cols)
        print(name, scale, f"{p.dates[i]:%Y-%m-%d}", len(cols), "stocks", f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
