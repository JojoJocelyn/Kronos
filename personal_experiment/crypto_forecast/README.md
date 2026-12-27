# Kronos zero-shot forecasts: BTC, ETH, ARB

Probabilistic OHLCVA path forecasts from the pretrained **Kronos-base** model, plus a walk-forward
check against simple baselines. **Research only**: there's no trading or order code. The spec is
[`AGENTS_crypto_forecast.md`](AGENTS_crypto_forecast.md).

## Result (2026-12-25): zero-shot Kronos-base is not useful for these assets

The project was wrapped up after the daily walk-forward evaluation. **Kronos lost to every simple baseline.**
The hourly backtest was not run: it was stopped at the owner's request after the daily results. Snapshots are in
[`results/`](results/).

Test split: 47 weekly origins in 2026 (validation: 2025), 100 Kronos paths per origin, and 1,000 paths per baseline.
CRPS is measured on returns (lower is better):

| asset | horizon | Kronos | hist-vol MC | GARCH | block bootstrap | persistence | Kronos 90% interval coverage |
|---|---|---|---|---|---|---|---|
| BTC | 7 d | 0.090 | 0.036 | 0.036 | 0.036 | 0.048 | 26% |
| BTC | 30 d | 0.192 | 0.101 | 0.105 | 0.111 | 0.135 | 17% |
| ETH | 7 d | 0.115 | 0.046 | 0.047 | 0.047 | 0.062 | 38% |
| ETH | 30 d | 0.248 | 0.120 | 0.126 | 0.132 | 0.163 | 13% |
| ARB | 7 d | 0.312 | 0.082 | 0.083 | 0.082 | 0.111 | 32% |
| ARB | 30 d | 0.664 | 0.223 | 0.233 | 0.242 | 0.295 | 13% |

- **Error:** Kronos's CRPS is 2–4× worse than the baselines. The 95% moving-block bootstrap intervals for the Kronos-minus-baseline
  difference exclude zero at 7 days for every asset, and at 30 days against every baseline except persistence (for BTC and ETH)
  and block bootstrap (for BTC).
  Monte Carlo noise at 50 paths is about 10× smaller than these gaps, so the gaps are model error, not sampling noise.
- **Overconfident ranges:** baselines' 90% intervals cover 68–96% of outcomes, but Kronos's cover only 13–38%.
- **Up/down:** Kronos gave P(up) ≈ 0.65–0.75 on average, while prices rose in only 36–49% of the test windows. Platt recalibration fit
  on 2025 shrinks the slope to about 0, which means the raw probability carries almost no information about the outcome.
- **Likely cause:** forecasts pull strongly back toward the average of each 256-bar window (see Method notes). In the 2026
  downtrend this produced a rebound forecast almost every week.

These are zero-shot results for one configuration (256-bar lookback, T = 1.0, top_p = 0.9, Coinbase data with approximated
`amount`). Fine-tuning, other lookbacks or sampling settings, and the hourly horizon were not evaluated.

## What is pinned

| item | value |
|---|---|
| Kronos code | repo root, commit `67b630e` (imported, not modified) |
| Model | `NeoQuasar/Kronos-base` @ `2b554741eca47781b64468546e77fef3e85130e6` (MIT) |
| Tokenizer | `NeoQuasar/Kronos-Tokenizer-base` @ `0e0117387f39004a9016484a186a908917e22426` (MIT) |
| Context limit | 512 tokens. 256 + 168 = 424, so no truncation in any run |
| Pretraining cutoff | June 2024, per the paper's appendix. All backtest origins are on or after 2025‑01‑01 |
| Python deps | `pyproject.toml` (torch 2.5.1, pandas 2.2.2, …) |

## Data

- **Venue:** Coinbase Exchange public REST candles. Pairs: BTC‑USD, ETH‑USD, ARB‑USD, all quoted in **USD** (not USDT). It needs no
  credentials. We chose it because it's authorized for US users. okx.com and Binance.com restrict US residents, and Binance.US's ARB market is too thin.
- **Candle boundaries:** each candle covers `[open_time, close_time)` in UTC, and only candles with `close_time <= retrieval time` are kept. Daily candles
  start at 00:00 UTC.
- **`amount` is approximated.** Coinbase reports base-asset volume only, so `amount = volume × mean(OHLC)`.
  That's the upstream `KronosPredictor` fallback, and every data file and manifest is labeled with it. When checked against exact
  turnover (an OKX sample), the median error was about 0.1% for hourly bars and 0.3–0.6% for daily bars, with no bias.
- **Missing bars** are Coinbase exchange halts (2025‑10‑25, 2026‑05‑08, 2026‑12‑19, identical for all pairs).
  The default `gap_policy: halt_flat` fills at most 6 missing bars per window. Each one becomes a flat candle at the previous
  close with volume 0, and is flagged `filled=True` in the inputs and manifests. That mirrors the zero-volume flat candles Coinbase
  itself emits during some halts. **No trades are invented.** `gap_policy: strict` rejects any window with a gap.

## Inference

- **Paths are kept, not averaged.** Upstream `auto_regressive_inference` averages the sampled paths
  (`np.mean(preds, axis=1)`). `src/inference/kronos_paths.py` runs the same loop but keeps every path as
  `[series, sample, step, feature]`. Tests check that the mean of our paths equals upstream's output for the same seed.
- **KV cache (optional, on by default).** Upstream re-runs the full window through the transformer at every
  step. Self-attention is causal, and the window never truncates here, so caching keys and values is exact. It's tested against
  the reference loop: hidden states match within 1e-4, and sampled paths match for the same seed on both Kronos-small and Kronos-base. The 256-bar
  window is also processed once per series and copied to every path. On an M1 Pro CPU, 3 assets × 200 paths × 168 steps
  takes **316 s**, compared with roughly an hour before.
- **Device:** `auto` picks CUDA, otherwise CPU. MPS was slower and erratic for the cached loop on an M1 Pro; force it with `--device mps`.
- **One generation per run:** each run generates the longest horizon once, and shorter horizons are its prefix. This is valid because the
  tokenizer decoder is causal, and a test checks it.
- **Sampling settings:** T = 1.0, top_p = 0.9, top_k = 0. top_p < 1 truncates the learned distribution, which the manifest notes.
  The seed rule is `torch.manual_seed(seed + series_index)`.
- **Invalid candles:** generated candles that break OHLC or positivity rules are **reported, never repaired**. That's typically 1–7% of
  candles at 168 steps.

## Commands

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r <(grep -oE '"[^"]+==[^"]+"' pyproject.toml | tr -d '"')
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1        # public weights; a stale ~/.cache HF token otherwise causes 401s

.venv/bin/python -m pytest                     # 19 tests (synthetic fixtures + real-model equivalence)
.venv/bin/python cli.py fetch                  # candles -> data/coinbase/*.parquet + .meta.json
.venv/bin/python cli.py forecast --smoke       # 10 paths (smoke test)
.venv/bin/python cli.py forecast               # 200 paths, hourly (24h, 168h) + daily (7d, 30d)
.venv/bin/python cli.py event-probability --run outputs/runs/<run> --asset BTC --kind touch_below --K 45000 --step 168
.venv/bin/python cli.py backtest               # walk-forward, 100 paths/origin, resumable
.venv/bin/python cli.py backtest --budget-study
.venv/bin/python cli.py report                 # outputs/report.md
```

Settings live in `configs/default.json`: pairs, intervals, lookback, horizons, samples, seed, device, thresholds,
event moves, splits and baselines. For a GPU (Colab or Lightning AI), see `scripts/cloud_run.sh`.

## Outputs

- `outputs/runs/<run_id>/` is immutable; a run never overwrites an existing folder. It holds:
  - `manifest.json`: provider, pairs, retrieval times, cutoff, model revisions, code commit, sampling settings, device, runtime, gap policy, warnings
  - `input_<ASSET>.parquet`: the exact context window, with the `filled` flag
  - `paths.parquet`: every raw path as a long table (`asset, sample, step, open_time, open … amount`)
  - `summary.json` and `summary.csv`: per asset and horizon, the last close and time, mean and median terminal price, expected return,
    the 5/25/75/95% quantiles, P(up) and P(down) with Monte Carlo standard errors, P(max drawdown > 5/10/20%), event probabilities, and OHLC violation rates
  - `charts/fan_<ASSET>.png` and `forecast.md`
- `outputs/backtest_n100/<run>/` holds `forecasts/*.npz` (written before any outcome is read), `scores.parquet`,
  the metric CSVs, `reliability.png` and `manifest.json`.
- `outputs/report.md` is the combined report.

## Method notes and limitations

- **Probabilities are model-implied.** Terminal events use the close at step H. Barrier events use the maximum generated high or minimum low in the
  live forecast. In the backtest, barrier events are **close-based for every model**, because baselines have no intrabar high or low.
- **Uncertainty at the extremes:** standard errors are binomial. When 0 or n paths hit an event, the rule-of-three bound is shown instead.
- **Independent assets:** BTC, ETH and ARB are sampled independently, so nothing here supports joint or portfolio statements.
- **Pull toward the window average:** Kronos normalizes each 256-bar window by its own mean and standard deviation. Its forecasts pull strongly
  toward that window's average. On 2026‑12‑25, daily BTC sat 1.9 standard deviations below its window mean, and the model gave
  +27% in 7 days (200/200 paths up). Hourly BTC sat 2.4 standard deviations above, and the model gave −4.8% in 24 h. This matches upstream
  `KronosPredictor` exactly, so it's model behavior, not a bug. **Read live forecasts alongside the backtest.**
- **Missing inputs:** Kronos has no inputs for news, on-chain data, funding rates or liquidations. Regime shifts and long-horizon error can
  dominate, and more samples reduce Monte Carlo noise but not model bias.
- **ARB in pretraining:** we don't assume ARB was in the pretraining data.
- **Not implemented:** temperature or top-p tuning on validation, fine-tuning, and any prediction-market comparison (optional in the spec).
