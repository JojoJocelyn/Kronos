"""Kronos BTC/ETH/ARB research CLI. Research only: no trading, no order submission.

  python cli.py fetch              # download + validate candles
  python cli.py forecast           # zero-shot Kronos paths + summaries for the latest cutoff
  python cli.py event-probability  # custom price-event queries on a saved forecast run
  python cli.py backtest           # walk-forward Kronos vs baselines
  python cli.py report             # Markdown report with charts
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # public weights; ignore stale local HF tokens

import pandas as pd

ROOT = Path(__file__).resolve().parent


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    for k in ("data_dir", "output_dir"):
        cfg[k] = str((ROOT / cfg[k]).resolve())
    return cfg


def cmd_fetch(cfg, args):
    from src.data import candles, coinbase

    retrieved_at = pd.Timestamp.now(tz="UTC")
    intervals = [args.interval] if args.interval else [r["interval"] for r in cfg["runs"].values()]
    for asset, pair in cfg["assets"].items():
        product = coinbase.get_product(pair)
        if product["quote_currency"] != cfg["quote_currency"]:
            raise ValueError(f"{pair} quotes {product['quote_currency']}, config expects {cfg['quote_currency']}")
        for interval in intervals:
            raw = coinbase.fetch_candles(pair, interval, pd.Timestamp(cfg["history_start"][interval], tz="UTC"), retrieved_at)
            df = candles.finalize(raw, interval, retrieved_at)
            report = candles.validate(df, interval)
            meta = {
                "provider": "Coinbase Exchange public REST /products/{id}/candles",
                "venue": cfg["venue"], "asset": asset, "pair": pair, "quote_currency": product["quote_currency"],
                "product_status": product["status"], "interval": interval,
                "candle_convention": "[open_time, close_time) UTC; only candles with close_time <= retrieved_at",
                "retrieved_at": retrieved_at.isoformat(),
                "last_completed_open_time": str(df["open_time"].iloc[-1]),
                "last_completed_close_time": str(df["close_time"].iloc[-1]),
                "last_completed_close": float(df["close"].iloc[-1]),
                "amount_source": candles.AMOUNT_SOURCE_APPROX,
                "missing_bar_policy": "no fill; windows with gaps are rejected (forecast) or skipped (backtest)",
                "validation": report,
            }
            path = candles.data_path(cfg["data_dir"], cfg["venue"], pair, interval)
            candles.save(df, meta, path)
            print(f"{pair} {interval}: {report['rows']} candles {report['first_open_time']} -> {report['last_open_time']}, "
                  f"missing={report['missing_bars']} in {report['gap_count']} gaps, ok={report['ok']} -> {path.relative_to(ROOT)}")


def cmd_forecast(cfg, args):
    from src import report
    from src.forecast.run import run_forecast

    s = cfg["sampling"]
    n = 10 if args.smoke else (args.samples or s["n_samples"])
    for run_name in args.runs:
        out = run_forecast(cfg, run_name, n, args.seed or s["seed"], args.device or s["device"], cutoff=args.cutoff)
        manifest = json.loads((out / "manifest.json").read_text())
        for asset in manifest["assets_forecast"]:
            report.fan_chart(out, asset)
        (out / "forecast.md").write_text(report.forecast_markdown(out))
        print(f"{run_name}: {out.relative_to(ROOT)}  ({manifest['runtime_seconds']:.0f}s on {manifest['sampling']['device']})")
        for w in manifest["warnings"]:
            print("  warning:", w)


def cmd_event_probability(cfg, args):
    import pandas as pd

    from src.forecast import summary
    from src.forecast.run import frame_to_paths

    run = Path(args.run)
    m = json.loads((run / "manifest.json").read_text())
    paths = frame_to_paths(pd.read_parquet(run / "paths.parquet"), args.asset)
    step = args.step or m["generated_steps"]
    fn = {"terminal_above": summary.terminal_prob_above, "touch_above": summary.barrier_prob_up,
          "touch_below": summary.barrier_prob_down}[args.kind]
    r = fn(paths, args.K, step)
    end = pd.Timestamp(m["cutoff_utc"]) + step * pd.Timedelta(m["interval"].replace("1d", "1D"))
    print(json.dumps({"asset": args.asset, "kind": args.kind, "K": args.K, "step": step, "window_end_utc": str(end),
                      **r, "note": "model-implied, uncalibrated; resolution uses Coinbase candle OHLC, not any "
                                   "contract's settlement source"}, indent=2))


def cmd_backtest(cfg, args):
    from src.evaluation import backtest

    s, bt = cfg["sampling"], cfg["backtest"]
    if args.budget_study:
        t = backtest.budget_study(cfg, Path(cfg["output_dir"]), args.device or s["device"])
        print(t.to_string(index=False))
        return
    n = args.samples or bt["n_samples"]
    out = Path(cfg["output_dir"]) / f"backtest_n{n}"  # keyed by sample count so smoke runs never mix in
    for run_name in args.runs:
        backtest.generate(cfg, run_name, out, args.device or s["device"], n, args.seed or s["seed"],
                          max_origins=args.max_origins)
        df = backtest.score(cfg, run_name, out)
        print(f"{run_name}: scored {len(df)} rows -> {(out / run_name / 'scores.parquet').relative_to(ROOT)}")


def cmd_report(cfg, args):
    from src import report
    from src.evaluation import backtest

    out = Path(cfg["output_dir"])
    parts = ["# Kronos BTC / ETH / ARB — zero-shot research report", "",
             "Research only: no trading or order submission. Venue: Coinbase Exchange USD spot pairs. "
             "Probabilities are model-implied; see the calibration tables before reading them as real-world odds. "
             "Kronos has no native inputs for news, on-chain activity, funding rates or liquidations; regime shifts "
             "and long-horizon error accumulation may dominate; more samples reduce Monte Carlo noise, not model bias. "
             "BTC/ETH/ARB are sampled independently, so no joint distribution or portfolio risk is implied.", ""]
    runs = sorted((out / "runs").glob("*/manifest.json"))
    latest = {}
    for m in runs:
        latest[json.loads(m.read_text())["interval"]] = m.parent
    for interval, run_dir in sorted(latest.items()):
        parts += [f"Latest {interval} forecast run: `{run_dir.relative_to(ROOT)}`", "",
                  (run_dir / "forecast.md").read_text().replace("](charts/", f"]({run_dir.relative_to(out)}/charts/")
                  .replace("# Kronos zero-shot", "## Kronos zero-shot"), ""]
    for run_name in cfg["runs"]:
        sp = out / f"backtest_n{args.backtest_samples or cfg['backtest']['n_samples']}" / run_name / "scores.parquet"
        if not sp.exists():
            continue
        import pandas as pd
        scores = pd.read_parquet(sp)
        point, diffs, events, rel = backtest.aggregate(scores, cfg, run_name)
        tables = sp.parent
        point.to_csv(tables / "point_distribution_metrics.csv", index=False)
        diffs.to_csv(tables / "crps_vs_baselines.csv", index=False)
        events.to_csv(tables / "event_metrics.csv", index=False)
        skipped = json.loads((tables / "skipped_origins.json").read_text())
        want = {(a, h, e) for a in cfg["assets"] for h in cfg["runs"][run_name]["horizons"] for e in ("up", "touch_down_5pct")}
        chart = report.reliability_chart(rel, run_name, tables / "reliability.png", want)
        parts.append(report.backtest_markdown(cfg, run_name, point, diffs, events, scores, skipped,
                                              chart.relative_to(out) if chart else None))
    for bs in sorted(out.glob("budget_study_*/summary.csv")):
        import pandas as pd
        meta = json.loads((bs.parent / "meta.json").read_text())
        parts += [f"## Sampling budget study — {meta['run']} h={meta['horizon']} ({len(meta['origins'])} test origins, "
                  f"{meta['n_max']} paths drawn, device {meta['device']})", "",
                  "crps = expected CRPS (returns) at that budget; crps_mc_std / p_up_mc_std = Monte Carlo spread across "
                  "disjoint path groups at the same origin (sampling noise, not model error); runtime for one asset.", "",
                  report.df_md(pd.read_csv(bs)), ""]
    (out / "report.md").write_text("\n".join(parts))
    print(f"wrote {(out / 'report.md').relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--interval", choices=["1h", "1d"])

    fc = sub.add_parser("forecast")
    fc.add_argument("--runs", nargs="+", default=["hourly", "daily"])
    fc.add_argument("--samples", type=int)
    fc.add_argument("--smoke", action="store_true", help="10 paths")
    fc.add_argument("--seed", type=int)
    fc.add_argument("--device")
    fc.add_argument("--cutoff", help="UTC information time; default = latest common completed candle")

    ep = sub.add_parser("event-probability")
    ep.add_argument("--run", required=True, help="run folder under outputs/runs")
    ep.add_argument("--asset", required=True)
    ep.add_argument("--kind", required=True, choices=["terminal_above", "touch_above", "touch_below"])
    ep.add_argument("--K", type=float, required=True)
    ep.add_argument("--step", type=int, help="horizon in bars (default: all generated bars)")

    b = sub.add_parser("backtest")
    b.add_argument("--runs", nargs="+", default=["hourly", "daily"])
    b.add_argument("--samples", type=int, help="Kronos paths per origin (default backtest.n_samples)")
    b.add_argument("--seed", type=int)
    b.add_argument("--device")
    b.add_argument("--max-origins", type=int, help="limit origins (smoke test)")
    b.add_argument("--budget-study", action="store_true",
                   help="sample-budget study (1..1000 paths) on hourly 24h test origins instead of the backtest")

    r = sub.add_parser("report")
    r.add_argument("--backtest-samples", type=int, help="which backtest_n<N> folder to report (default backtest.n_samples)")

    args = p.parse_args()
    cfg = load_config(args.config)
    {"fetch": cmd_fetch, "forecast": cmd_forecast, "event-probability": cmd_event_probability,
     "backtest": cmd_backtest, "report": cmd_report}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
