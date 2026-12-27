"""One forecast run: common cutoff for all assets -> Kronos paths -> immutable run folder."""
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import candles
from src.forecast import summary
from src.inference import kronos_paths as kp


def git_commit(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception as e:  # noqa: BLE001 - manifest still written, with the reason
        return f"unknown ({e})"


def load_assets(cfg, interval):
    data, metas = {}, {}
    for asset, pair in cfg["assets"].items():
        data[asset], metas[asset] = candles.load(candles.data_path(cfg["data_dir"], cfg["venue"], pair, interval))
    return data, metas


def common_cutoff(data: dict) -> pd.Timestamp:
    """Latest time at which every asset has a completed candle (keeps all assets on one clock)."""
    return min(df["close_time"].iloc[-1] for df in data.values())


def paths_to_frame(paths: np.ndarray, assets, future_times) -> pd.DataFrame:
    """[A, S, H, 6] -> long table (asset, sample, step, open_time, features...). step is 1-based."""
    A, S, H, _ = paths.shape
    idx = pd.MultiIndex.from_product([assets, range(S), range(1, H + 1)], names=["asset", "sample", "step"])
    df = pd.DataFrame(paths.reshape(-1, 6), index=idx, columns=kp.FEATURES).reset_index()
    times = {a: ft for a, ft in zip(assets, future_times)}
    df["open_time"] = [times[a][s - 1] for a, s in zip(df["asset"], df["step"])]
    return df


def frame_to_paths(df: pd.DataFrame, asset: str) -> np.ndarray:
    sub = df[df["asset"] == asset].sort_values(["sample", "step"])
    S, H = sub["sample"].nunique(), sub["step"].nunique()
    return sub[kp.FEATURES].to_numpy().reshape(S, H, 6)


def run_forecast(cfg, run_name, n_samples, seed, device, cutoff=None, tokenizer=None, model=None):
    rc = cfg["runs"][run_name]
    interval, lookback, horizons = rc["interval"], rc["lookback"], rc["horizons"]
    H = max(horizons)
    s = cfg["sampling"]
    data, metas = load_assets(cfg, interval)
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else common_cutoff(data)

    contexts, futures, assets, blockers = [], [], [], {}
    for asset, df in data.items():
        try:
            ctx = candles.context_window(df, cutoff, lookback, interval, cfg["gap_policy"], cfg["max_filled_bars"])
        except ValueError as e:
            blockers[asset] = str(e)
            continue
        contexts.append(ctx)
        futures.append(candles.future_open_times(ctx["open_time"].iloc[-1], H, interval))
        assets.append(asset)
    if not assets:
        raise RuntimeError(f"no asset has a usable context window: {blockers}")

    device = kp.pick_device(device)
    if tokenizer is None:
        tokenizer, model = kp.load_model(cfg, device)
    paths, info = kp.sample_paths(tokenizer, model, contexts, futures, H, n_samples, seed, device,
                                  T=s["T"], top_k=s["top_k"], top_p=s["top_p"],
                                  max_context=cfg["model"]["max_context"], clip=cfg["model"]["clip"],
                                  paths_per_batch=s["paths_per_batch"], kv_cache=s["kv_cache"])

    created = pd.Timestamp.now(tz="UTC")
    run_id = f"{run_name}_cutoff{cutoff:%Y%m%dT%H%MZ}_n{n_samples}_seed{seed}_{created:%Y%m%dT%H%M%SZ}"
    out = Path(cfg["output_dir"]) / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run

    summaries, warnings = {}, []
    for i, (asset, ctx) in enumerate(zip(assets, contexts)):
        ctx.to_parquet(out / f"input_{asset}.parquet", index=False)
        p0 = float(ctx["close"].iloc[-1])
        summaries[asset] = {"last_close": p0, "last_close_time_utc": str(ctx["close_time"].iloc[-1]),
                            "input_clip_rate": info["input_clip_rate"][i], "horizons": {}}
        for h in horizons:
            sm = summary.summarize(paths[i], p0, h, cfg["drawdown_thresholds"], cfg["event_moves"])
            sm["horizon_end_utc"] = str(futures[i][h - 1] + candles.interval_delta(interval))
            summaries[asset]["horizons"][str(h)] = sm
            if sm["ohlc_violations"]["any_violation_candle_rate"] > 0:
                warnings.append(f"{asset} h={h}: {sm['ohlc_violations']['any_violation_candle_rate']:.2%} of generated "
                                "candles violate OHLC/positivity constraints (raw paths kept unrepaired)")
        if ctx["filled"].any():
            warnings.append(f"{asset}: {int(ctx['filled'].sum())} missing input bar(s) filled by gap_policy={cfg['gap_policy']}: "
                            f"{list(ctx.loc[ctx['filled'], 'open_time'].astype(str))}")
        if info["input_clip_rate"][i] > 0:
            warnings.append(f"{asset}: {info['input_clip_rate'][i]:.2%} of normalized inputs clipped at ±{cfg['model']['clip']}")
    if n_samples < s["n_samples"]:
        warnings.append(f"reduced sample count: {n_samples} < configured {s['n_samples']}")
    warnings += [f"{a}: BLOCKED - {msg}" for a, msg in blockers.items()]
    warnings.append("Model-implied probabilities are not calibrated real-world probabilities; see backtest calibration.")
    warnings.append("Assets were sampled independently: no joint BTC/ETH/ARB distribution is implied.")

    paths_to_frame(paths, assets, futures).to_parquet(out / "paths.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    flat_rows = []
    for a, sa in summaries.items():
        for h, sm in sa["horizons"].items():
            row = {"asset": a, "horizon_steps": int(h), "last_close": sa["last_close"],
                   "last_close_time_utc": sa["last_close_time_utc"], "horizon_end_utc": sm["horizon_end_utc"]}
            row.update({k: v for k, v in sm.items() if isinstance(v, (int, float))})
            row["p_above_last_close"] = sm["p_above_last_close"]["p"]
            row["p_above_se"] = sm["p_above_last_close"]["se"]
            row.update({k: v["p"] for k, v in sm["drawdown"].items()})
            row["ohlc_violation_rate"] = sm["ohlc_violations"]["any_violation_candle_rate"]
            flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(out / "summary.csv", index=False)

    manifest = {
        "run_id": run_id, "created_utc": created.isoformat(), "purpose": "research only; no trading",
        "provider": {a: {k: metas[a][k] for k in ("provider", "venue", "pair", "quote_currency", "retrieved_at",
                                                  "last_completed_close_time", "amount_source")} for a in metas},
        "interval": interval, "lookback": lookback, "horizons": horizons, "generated_steps": H,
        "cutoff_utc": str(cutoff), "gap_policy": {"name": cfg["gap_policy"], "max_filled_bars": cfg["max_filled_bars"],
                                                   "description": candles.GAP_POLICIES[cfg["gap_policy"]]}, "assets_forecast": assets, "blockers": blockers,
        "model": cfg["model"], "kronos_code_commit": git_commit(kp.REPO_ROOT),
        "sampling": {"T": s["T"], "top_k": s["top_k"], "top_p": s["top_p"],
                     "top_p_note": "top_p<1 truncates the learned token distribution (nucleus), so paths are not "
                                   "draws from the raw model distribution", **{k: info[k] for k in
                                                                               ("n_samples", "seed", "seed_rule", "paths_per_batch", "device", "kv_cache")}},
        "runtime_seconds": info["seconds"],
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": __import__("torch").__version__},
        "paths_layout": "paths.parquet long table: asset, sample, step (1-based), open_time, open..amount; raw model output",
        "warnings": warnings,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return out
