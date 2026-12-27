"""Chronological walk-forward evaluation: Kronos vs baselines.

Stage 1 (`generate`): for each origin, build context windows from data with close_time <= origin
ONLY, sample Kronos and baseline paths, and persist them (timestamped) before any outcome is read.
Stage 2 (`score`): attach realized candles after the origin and compute metrics.

Splits: an origin belongs to a split only if its whole label window [origin, origin + H] lies
inside that split (purging labels that straddle the boundary). Origins are all
after the documented Kronos pretraining cutoff (2024-06).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import candles
from src.evaluation import baselines, metrics
from src.forecast.summary import max_drawdown
from src.inference import kronos_paths as kp

CLOSE = 3


def origins_for(cfg, run_name):
    rc, bt = cfg["runs"][run_name], cfg["backtest"]
    start, end = pd.Timestamp(bt["validation"][0], tz="UTC"), pd.Timestamp(bt["test"][1], tz="UTC")
    return pd.date_range(start, end, freq=bt["origin_every"][rc["interval"]], inclusive="left")


def split_of(origin, horizon_end, cfg):
    for name in ("validation", "test"):
        a, b = (pd.Timestamp(x, tz="UTC") for x in cfg["backtest"][name])
        if origin >= a and horizon_end <= b:
            return name
    return None


def generate(cfg, run_name, out_dir: Path, device: str, n_samples: int, seed: int, max_origins=None, log=print):
    rc = cfg["runs"][run_name]
    interval, lookback, H = rc["interval"], rc["lookback"], max(rc["horizons"])
    step = candles.interval_delta(interval)
    s = cfg["sampling"]
    data = {a: candles.load(candles.data_path(cfg["data_dir"], cfg["venue"], p, interval))[0]
            for a, p in cfg["assets"].items()}
    last_close_time = min(df["close_time"].iloc[-1] for df in data.values())
    out_dir = Path(out_dir) / run_name / "forecasts"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = kp.pick_device(device)
    tok, model = kp.load_model(cfg, device)

    origins = [o for o in origins_for(cfg, run_name) if o + H * step <= last_close_time]
    if max_origins:
        origins = origins[:max_origins]
    manifest = out_dir.parent / "manifest.json"
    if not manifest.exists():  # written once; later resumed runs must match it
        from src.forecast.run import git_commit
        manifest.write_text(json.dumps({
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "run": run_name, "interval": interval,
            "lookback": lookback, "horizons": rc["horizons"], "n_samples": n_samples, "seed_base": seed,
            "seed_rule": "Kronos seed = seed_base + origin_index*1000 (+ series index); baselines rng = seed_base + origin_index",
            "device": device, "model": cfg["model"], "kronos_code_commit": git_commit(kp.REPO_ROOT),
            "sampling": cfg["sampling"], "backtest": cfg["backtest"], "gap_policy": cfg["gap_policy"],
            "max_filled_bars": cfg["max_filled_bars"], "venue": cfg["venue"], "assets": cfg["assets"],
            "data_last_common_close_time": str(last_close_time),
            "origins_planned": [str(o) for o in origins]}, indent=2, default=str))
    elif json.loads(manifest.read_text())["n_samples"] != n_samples:
        raise ValueError(f"{manifest} was created with a different n_samples")
    skipped = []
    for k, origin in enumerate(origins):
        f = out_dir / f"{origin:%Y%m%dT%H%MZ}.npz"
        if f.exists():
            continue
        ctxs, assets = [], []
        for a, df in data.items():
            try:
                ctxs.append(candles.context_window(df, origin, lookback, interval, cfg["gap_policy"], cfg["max_filled_bars"]))
                assets.append(a)
            except ValueError as e:
                skipped.append({"origin": str(origin), "asset": a, "reason": str(e)})
        if not assets:
            continue
        futs = [candles.future_open_times(c["open_time"].iloc[-1], H, interval) for c in ctxs]
        t0 = time.time()
        paths, info = kp.sample_paths(tok, model, ctxs, futs, H, n_samples, seed + k * 1000, device,
                                      T=s["T"], top_k=s["top_k"], top_p=s["top_p"], max_context=cfg["model"]["max_context"],
                                      clip=cfg["model"]["clip"], paths_per_batch=s["paths_per_batch"], kv_cache=s["kv_cache"])
        base = {}
        rng = np.random.default_rng(seed + k)
        for a, c in zip(assets, ctxs):
            closes = c["close"].to_numpy(float)
            for name in cfg["backtest"]["baselines"]:
                kw = {"block": 24 if interval == "1h" else 5} if name == "block_bootstrap" else {}
                base[f"{a}|{name}"] = baselines.BASELINES[name](closes, H, cfg["backtest"]["baseline_samples"], rng, **kw).astype(np.float32)
        np.savez_compressed(
            f, kronos=paths.astype(np.float32), assets=np.array(assets),
            p0=np.array([c["close"].iloc[-1] for c in ctxs]), filled=np.array([int(c["filled"].sum()) for c in ctxs]),
            clip_rate=np.array(info["input_clip_rate"]), **{f"base__{k_}": v for k_, v in base.items()},
            meta=json.dumps({"origin": str(origin), "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                             "max_context_close_time": str(max(c["close_time"].iloc[-1] for c in ctxs)),
                             "seed": seed + k * 1000, "n_samples": n_samples, "device": device,
                             "kronos_seconds": info["seconds"]}))
        log(f"[{run_name}] {k + 1}/{len(origins)} origin {origin:%Y-%m-%d %H:%M} assets={assets} "
            f"kronos {time.time() - t0:.0f}s")
    (out_dir.parent / "skipped_origins.json").write_text(json.dumps(skipped, indent=2))
    return out_dir


def realized_path(df, origin, H, interval):
    """Realized closes/highs/lows for the H bars after origin; None if any bar is missing."""
    step = candles.interval_delta(interval)
    want = pd.date_range(origin, periods=H, freq=step)
    r = df.set_index("open_time").reindex(want)
    if r["close"].isna().any():
        return None
    return r[["high", "low", "close"]].to_numpy(float)


def event_set(p0, closes, h):
    """Binary events, evaluated identically for every model on CLOSE paths [S, H] (baselines have no
    intrabar high/low, so barrier touches here are close-based)."""
    c = closes[:, :h]
    return {
        "up": c[:, -1] > p0,
        "touch_up_5pct": c.max(axis=1) >= p0 * 1.05,
        "touch_down_5pct": c.min(axis=1) <= p0 * 0.95,
        "maxdd_gt_5pct": max_drawdown(c, p0) > 0.05,
    }


def score(cfg, run_name, out_dir: Path):
    """Per (origin, asset, horizon, model) rows; outcomes are read only here."""
    rc = cfg["runs"][run_name]
    interval = rc["interval"]
    data = {a: candles.load(candles.data_path(cfg["data_dir"], cfg["venue"], p, interval))[0]
            for a, p in cfg["assets"].items()}
    rows = []
    for f in sorted((Path(out_dir) / run_name / "forecasts").glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        origin = pd.Timestamp(meta["origin"])
        assert pd.Timestamp(meta["max_context_close_time"]) <= origin, "lookahead in persisted forecast"
        for i, a in enumerate(z["assets"]):
            # Paths are stored as float32; compare them with p0 at the same precision, otherwise a flat
            # (persistence) path is "above" or "below" p0 purely by rounding.
            p0 = float(np.float32(z["p0"][i]))
            for h in rc["horizons"]:
                end = origin + h * candles.interval_delta(interval)
                sp = split_of(origin, end, cfg)
                real = realized_path(data[a], origin, h, interval)
                if sp is None or real is None:
                    continue
                y = real[-1, 2]
                y_events = {e: float(v[0]) for e, v in event_set(p0, real[None, :, 2], h).items()}
                models = {"kronos": z["kronos"][i][:, :h, CLOSE]}
                models.update({n: z[f"base__{a}|{n}"][:, :h] for n in cfg["backtest"]["baselines"]})
                for name, cl in models.items():
                    term = cl[:, -1].astype(float)
                    rets, y_ret = term / p0 - 1, y / p0 - 1
                    point = float(np.median(term))
                    lo50, hi50 = metrics.interval(rets, 0.5)
                    lo90, hi90 = metrics.interval(rets, 0.9)
                    row = {"origin": origin, "split": sp, "asset": a, "horizon": h, "model": name, "n": len(term),
                           "p0": p0, "y": y, "point": point, "abs_err": abs(point - y), "sq_err": (point - y) ** 2,
                           "ret_err": point / p0 - 1 - y_ret, "abs_ret_err": abs(point / p0 - 1 - y_ret),
                           "dir_hit": float(np.sign(point - p0) == np.sign(y - p0)),
                           "crps": metrics.crps_sample(rets, y_ret), "pinball": metrics.pinball(rets, y_ret),
                           "cov50": float(lo50 <= y_ret <= hi50), "cov90": float(lo90 <= y_ret <= hi90),
                           "width50": hi50 - lo50, "width90": hi90 - lo90,
                           "filled_input_bars": int(z["filled"][i]), "input_clip_rate": float(z["clip_rate"][i])}
                    ev = event_set(p0, cl.astype(float), h)
                    for e, hits in ev.items():
                        row[f"p_{e}"] = float(hits.mean())
                        row[f"y_{e}"] = y_events[e]
                    if name == "kronos" and len(term) >= 2:  # Monte Carlo variability: CRPS on two disjoint halves
                        half = len(term) // 2
                        row["crps_half_a"] = metrics.crps_sample(rets[:half], y_ret)
                        row["crps_half_b"] = metrics.crps_sample(rets[half:2 * half], y_ret)
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(Path(out_dir) / run_name / "scores.parquet", index=False)
    return df


EVENTS = ["up", "touch_up_5pct", "touch_down_5pct", "maxdd_gt_5pct"]


def aggregate(df: pd.DataFrame, cfg, run_name):
    """Tables: point/distribution metrics by split/asset/horizon/model, block-bootstrap CIs for
    Kronos-minus-baseline CRPS, event Brier/log-loss/ECE raw and Platt-calibrated (fit on validation)."""
    interval = cfg["runs"][run_name]["interval"]
    spacing = pd.Timedelta(cfg["backtest"]["origin_every"][interval])
    g = df.groupby(["split", "asset", "horizon", "model"])
    point = g.agg(n_origins=("y", "size"), MAE=("abs_err", "mean"), RMSE=("sq_err", lambda x: float(np.sqrt(x.mean()))),
                  MAE_return=("abs_ret_err", "mean"), mean_return_error=("ret_err", "mean"), dir_acc=("dir_hit", "mean"),
                  CRPS_return=("crps", "mean"), pinball=("pinball", "mean"), cov50=("cov50", "mean"),
                  cov90=("cov90", "mean"), width50=("width50", "mean"), width90=("width90", "mean")).reset_index()

    diffs = []
    for (sp, a, h), sub in df.groupby(["split", "asset", "horizon"]):
        piv = sub.pivot_table(index="origin", columns="model", values="crps").sort_index()
        block = max(1, int(np.ceil(h * candles.interval_delta(interval) / spacing)))
        for b in cfg["backtest"]["baselines"]:
            if "kronos" in piv and b in piv:
                d = (piv["kronos"] - piv[b]).dropna().to_numpy()
                if len(d) >= 3:
                    mean, lo, hi = metrics.block_bootstrap_mean_ci(d, block)
                    diffs.append({"split": sp, "asset": a, "horizon": h, "baseline": b, "n_origins": len(d),
                                  "block_len": block, "crps_diff_mean": mean, "ci95_lo": lo, "ci95_hi": hi})
        k = sub[sub["model"] == "kronos"]
        if "crps_half_a" in k:
            mc = (k["crps_half_a"] - k["crps_half_b"]).abs().mean()
            diffs_mc = {"split": sp, "asset": a, "horizon": h, "baseline": "MC_noise(|CRPS half A - half B|)",
                        "n_origins": len(k), "block_len": None, "crps_diff_mean": float(mc), "ci95_lo": None, "ci95_hi": None}
            diffs.append(diffs_mc)

    ev_rows, rel = [], {}
    for (a, h, m), sub in df.groupby(["asset", "horizon", "model"]):
        val, test = sub[sub["split"] == "validation"], sub[sub["split"] == "test"]
        for e in EVENTS:
            for label, part in (("validation", val), ("test", test)):
                if len(part) == 0:
                    continue
                p, y = part[f"p_{e}"].to_numpy(), part[f"y_{e}"].to_numpy()
                r, ece = metrics.reliability(p, y)
                ev_rows.append({"asset": a, "horizon": h, "model": m, "event": e, "split": label, "calibration": "raw",
                                "n": len(p), "base_rate": float(y.mean()), "mean_p": float(p.mean()),
                                "brier": metrics.brier(p, y), "log_loss": metrics.log_loss(p, y), "ece": ece})
                rel[(a, h, m, e, label, "raw")] = r
            if m == "kronos" and len(val) >= 10 and len(test) and 0 < val[f"y_{e}"].mean() < 1:
                ab = metrics.fit_platt(val[f"p_{e}"].to_numpy(), val[f"y_{e}"].to_numpy())
                p = metrics.apply_platt(test[f"p_{e}"].to_numpy(), ab)
                y = test[f"y_{e}"].to_numpy()
                r, ece = metrics.reliability(p, y)
                ev_rows.append({"asset": a, "horizon": h, "model": m, "event": e, "split": "test",
                                "calibration": f"platt(a={ab[0]:.2f},b={ab[1]:.2f}) fit on validation", "n": len(p),
                                "base_rate": float(y.mean()), "mean_p": float(p.mean()), "brier": metrics.brier(p, y),
                                "log_loss": metrics.log_loss(p, y), "ece": ece})
                rel[(a, h, m, e, "test", "platt")] = r
    return point, pd.DataFrame(diffs), pd.DataFrame(ev_rows), rel


def budget_study(cfg, out_dir: Path, device: str, run_name="hourly", horizon=24, n_max=1000,
                 budgets=(1, 10, 50, 100, 200, 1000), n_origins=8, seed=777, log=print):
    """Sampling budget vs runtime and forecast quality on test-split origins.

    For each origin/asset, draw n_max Kronos paths once; for budget b, split them into
    min(n_max // b, 20) disjoint groups of b paths and score each group's CRPS. The mean over groups
    estimates expected CRPS at budget b; the std across groups is pure Monte Carlo variability (same
    model, same origin), reported separately from forecast error. Runtime is measured by actually
    sampling b paths once on the first origin."""
    rc = cfg["runs"][run_name]
    interval, lookback = rc["interval"], rc["lookback"]
    step = candles.interval_delta(interval)
    s = cfg["sampling"]
    data = {a: candles.load(candles.data_path(cfg["data_dir"], cfg["venue"], p, interval))[0]
            for a, p in cfg["assets"].items()}
    last = min(df["close_time"].iloc[-1] for df in data.values())
    test_origins = [o for o in origins_for(cfg, run_name) if split_of(o, o + horizon * step, cfg) == "test"
                    and o + horizon * step <= last]
    pick = np.linspace(0, len(test_origins) - 1, min(n_origins, len(test_origins))).round().astype(int)
    origins = [test_origins[i] for i in sorted(set(pick))]
    device = kp.pick_device(device)
    tok, model = kp.load_model(cfg, device)
    kw = dict(T=s["T"], top_k=s["top_k"], top_p=s["top_p"], max_context=cfg["model"]["max_context"],
              clip=cfg["model"]["clip"], paths_per_batch=s["paths_per_batch"], kv_cache=s["kv_cache"])

    runtime = {}
    ctx0 = candles.context_window(data["BTC"], origins[0], lookback, interval, cfg["gap_policy"], cfg["max_filled_bars"])
    fut0 = candles.future_open_times(ctx0["open_time"].iloc[-1], horizon, interval)
    for b in budgets:
        _, info = kp.sample_paths(tok, model, [ctx0], [fut0], horizon, b, seed, device, **kw)
        runtime[b] = info["seconds"]
        log(f"[budget] runtime b={b}: {info['seconds']:.1f}s")

    rows = []
    for k, origin in enumerate(origins):
        for a, df in data.items():
            try:
                ctx = candles.context_window(df, origin, lookback, interval, cfg["gap_policy"], cfg["max_filled_bars"])
            except ValueError:
                continue
            real = realized_path(df, origin, horizon, interval)
            if real is None:
                continue
            fut = candles.future_open_times(ctx["open_time"].iloc[-1], horizon, interval)
            paths, _ = kp.sample_paths(tok, model, [ctx], [fut], horizon, n_max, seed + k, device, **kw)
            p0 = float(ctx["close"].iloc[-1])
            rets = paths[0, :, -1, CLOSE] / p0 - 1
            y_ret = real[-1, 2] / p0 - 1
            for b in budgets:
                groups = min(n_max // b, 20)
                crps = [metrics.crps_sample(rets[g * b:(g + 1) * b], y_ret) for g in range(groups)]
                rows.append({"origin": origin, "asset": a, "budget": b, "groups": groups,
                             "crps_mean": float(np.mean(crps)),
                             "crps_mc_std": float(np.std(crps, ddof=1)) if groups > 1 else np.nan,
                             "p_up_mc_std": float(np.std([(rets[g * b:(g + 1) * b] > 0).mean() for g in range(groups)],
                                                         ddof=1)) if groups > 1 else np.nan})
        log(f"[budget] origin {k + 1}/{len(origins)} {origin:%Y-%m-%d}")
    df = pd.DataFrame(rows)
    table = df.groupby("budget").agg(n=("crps_mean", "size"), crps=("crps_mean", "mean"),
                                     crps_mc_std=("crps_mc_std", "mean"), p_up_mc_std=("p_up_mc_std", "mean")).reset_index()
    table["runtime_s_one_asset"] = table["budget"].map(runtime)
    out = Path(out_dir) / f"budget_study_{run_name}_h{horizon}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_origin.csv", index=False)
    table.to_csv(out / "summary.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"origins": [str(o) for o in origins], "n_max": n_max, "device": device,
                                               "seed": seed, "horizon": horizon, "run": run_name}, indent=2))
    return table
