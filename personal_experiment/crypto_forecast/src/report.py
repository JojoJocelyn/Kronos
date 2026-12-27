"""Charts and Markdown report."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.forecast import summary  # noqa: E402
from src.forecast.run import frame_to_paths  # noqa: E402

N_SHOWN_PATHS = 25
INK, MUTED, BAND, LINE, PATH = "#1f2328", "#6e7781", "#3b6fd6", "#1d3f8f", "#9aa4b2"


def fan_chart(run_dir: Path, asset: str, history_bars: int = 120) -> Path:
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "manifest.json").read_text())
    ctx = pd.read_parquet(run_dir / f"input_{asset}.parquet").tail(history_bars)
    df = pd.read_parquet(run_dir / "paths.parquet")
    paths = frame_to_paths(df, asset)
    times = df[(df["asset"] == asset) & (df["sample"] == 0)].sort_values("step")["open_time"]
    c = summary.curves(paths)
    S = paths.shape[0]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(ctx["open_time"], ctx["close"], color=INK, lw=1.4, label="observed close (completed candles)")
    if ctx["filled"].any():
        f = ctx[ctx["filled"]]
        ax.scatter(f["open_time"], f["close"], color="#cf222e", s=14, zorder=5, label="filled halt bar (gap policy)")
    show = np.random.default_rng(0).choice(S, size=min(N_SHOWN_PATHS, S), replace=False)
    for k, s in enumerate(show):
        ax.plot(times, paths[s, :, 3], color=PATH, lw=0.6, alpha=0.55,
                label=f"{len(show)} of {S} sampled paths (display subsample)" if k == 0 else None)
    ax.fill_between(times, c["q05"], c["q95"], color=BAND, alpha=0.14, lw=0, label="5–95% band (all paths)")
    ax.fill_between(times, c["q25"], c["q75"], color=BAND, alpha=0.28, lw=0, label="25–75% band")
    ax.plot(times, c["median"], color=LINE, lw=1.8, label="median")
    ax.plot(times, c["mean"], color=LINE, lw=1.2, ls="--", label="mean")
    ax.axvline(ctx["close_time"].iloc[-1], color=MUTED, lw=0.8, ls=":")
    ax.set_title(f"{asset}/{m['provider'][asset]['quote_currency']} {m['interval']} — Kronos-base zero-shot, "
                 f"{S} paths, cutoff {m['cutoff_utc'][:16]} UTC", loc="left", fontsize=11, color=INK)
    ax.set_ylabel(f"price ({m['provider'][asset]['quote_currency']})", color=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#d0d7de", lw=0.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    fig.text(0.01, 0.01, "Model-implied distribution, not calibrated probabilities. Research only.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = run_dir / "charts" / f"fan_{asset}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fmt_p(d):
    """p ± binomial MC SE; at 0 or n hits the SE is 0, so show the rule-of-three 95% bound instead."""
    if d["hits"] == 0:
        return f"0/{d['n']} (95% ≤ {3 / d['n']:.1%})"
    if d["hits"] == d["n"]:
        return f"{d['n']}/{d['n']} (95% ≥ {1 - 3 / d['n']:.1%})"
    return f"{d['p']:.1%} ± {d['se']:.1%}"


def forecast_markdown(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "manifest.json").read_text())
    s = json.loads((run_dir / "summary.json").read_text())
    L = [f"# Kronos zero-shot forecast — {m['interval']} run", "",
         f"- Cutoff (last completed candle close): **{m['cutoff_utc']}**",
         f"- Venue: Coinbase Exchange, USD pairs; model {m['model']['model_repo']}@{m['model']['model_revision'][:8]}, "
         f"code {m['kronos_code_commit'][:8]}",
         f"- Paths per asset: {m['sampling']['n_samples']}, T={m['sampling']['T']}, top_p={m['sampling']['top_p']}, "
         f"seed {m['sampling']['seed']}, device {m['sampling']['device']}, runtime {m['runtime_seconds']:.0f}s",
         f"- Amount field: {m['provider'][m['assets_forecast'][0]]['amount_source']}", ""]
    for asset, sa in s.items():
        L += [f"## {asset}", "", f"Last completed close **{sa['last_close']:,.6g}** at {sa['last_close_time_utc']}.", "",
              "| horizon | ends (UTC) | mean | median | exp. return | 5% | 25% | 75% | 95% | P(up) | P(down) | "
              + " | ".join(f"P(maxDD>{t:.0%})" for t in (0.05, 0.10, 0.20)) + " | OHLC-invalid candles |",
              "|" + "---|" * 15]
        for h, sm in sa["horizons"].items():
            dd = [fmt_p(sm["drawdown"][f"p_maxdd_gt_{t:.0%}"]) for t in (0.05, 0.10, 0.20)]
            L.append(f"| {h} bars | {sm['horizon_end_utc'][:16]} | {sm['mean_terminal']:,.6g} | {sm['median_terminal']:,.6g} | "
                     f"{sm['expected_return']:+.2%} | {sm['q05_terminal']:,.6g} | {sm['q25_terminal']:,.6g} | "
                     f"{sm['q75_terminal']:,.6g} | {sm['q95_terminal']:,.6g} | {fmt_p(sm['p_above_last_close'])} | "
                     f"{fmt_p(sm['p_below_last_close'])} | " + " | ".join(dd) +
                     f" | {sm['ohlc_violations']['any_violation_candle_rate']:.2%} |")
        L += ["", "Price events at the longest horizon (± = Monte Carlo standard error; few hits ⇒ unreliable):", "",
              "| event | K | P | hits/n |", "|---|---|---|---|"]
        last = sa["horizons"][str(max(int(h) for h in sa["horizons"]))]
        for name, e in last["events"].items():
            L.append(f"| {name} | {e['K']:,.6g} | {fmt_p(e)} | {e['hits']}/{e['n']} |")
        L += ["", f"![{asset} fan chart](charts/fan_{asset}.png)", ""]
    L += ["## Warnings", ""] + [f"- {w}" for w in m["warnings"]]
    return "\n".join(L) + "\n"


def reliability_chart(rel: dict, run_name: str, out: Path, asset_h_events) -> Path:
    """Reliability diagrams for Kronos raw vs Platt-calibrated on the test split."""
    keys = [k for k in rel if k[2] == "kronos" and k[4] == "test" and (k[0], k[1], k[3]) in asset_h_events]
    combos = sorted({(k[0], k[1], k[3]) for k in keys})
    if not combos:
        return None
    n = len(combos)
    cols = min(4, n)
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.2 * cols, 3.2 * rows_), squeeze=False)
    for ax, (a, h, e) in zip(axes.flat, combos):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
        for cal, color in (("raw", LINE), ("platt", "#d4752d")):
            r = rel.get((a, h, "kronos", e, "test", cal))
            if r:
                ax.plot([b["mean_p"] for b in r], [b["freq"] for b in r], marker="o", ms=3, color=color, lw=1.2,
                        label="raw" if cal == "raw" else "Platt (fit on validation)")
        ax.set_title(f"{a} h={h} {e}", fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7, colors=MUTED)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{run_name}: Kronos event reliability on test split (x = forecast p, y = observed frequency)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def df_md(df: pd.DataFrame, floatfmt="{:.4g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def backtest_markdown(cfg, run_name, point, diffs, events, scores, skipped, chart_rel) -> str:
    rc = cfg["runs"][run_name]
    bt = cfg["backtest"]
    k = scores[scores["model"] == "kronos"]
    L = [f"## Backtest — {run_name} ({rc['interval']}, lookback {rc['lookback']}, horizons {rc['horizons']})", "",
         f"Walk-forward origins every {bt['origin_every'][rc['interval']]} at 00:00 UTC. Validation {bt['validation'][0]} → "
         f"{bt['validation'][1]}, test {bt['test'][0]} → latest fully realized horizon; an origin is kept only if its whole "
         f"label window lies in one split (purged). All origins are after the paper's stated pretraining cutoff (June 2024). "
         f"Kronos {bt['n_samples']} paths/origin, baselines {bt['baseline_samples']} paths. Metrics on returns "
         f"(pred/last close − 1) unless in price units (MAE, RMSE). Point forecast = median of paths.", "",
         f"Origins scored: {k['origin'].nunique()} ; asset-origin windows skipped for data gaps: {len(skipped)}; "
         f"Kronos windows with filled halt bars: {int((k['filled_input_bars'] > 0).sum())}.", "",
         "### Test split — point and distribution metrics", "",
         df_md(point[point["split"] == "test"].drop(columns="split")), "",
         "### Kronos minus baseline CRPS (test; negative = Kronos better; 95% moving-block bootstrap CI)", "",
         df_md(diffs[diffs["split"] == "test"].drop(columns="split")), "",
         "MC_noise rows: mean |CRPS(first half of paths) − CRPS(second half)|, a rough scale of Monte Carlo error "
         "per origin at half the sample budget — separate from model forecast error.", "",
         "### Binary events — Brier / log loss / ECE (test), raw vs calibrated", "",
         f"Log loss clips p to [{1e-4}, {1 - 1e-4}]. Platt calibration is fit on validation only and applied to test.", "",
         df_md(events[events["split"] == "test"].drop(columns="split").sort_values(["asset", "horizon", "event", "model"])), ""]
    if chart_rel:
        L += [f"![reliability {run_name}]({chart_rel})", ""]
    return "\n".join(L) + "\n"
