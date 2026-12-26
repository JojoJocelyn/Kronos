# AGENTS.md — Kronos Stock Ranking

## Mission
Build a reproducible Python research application that uses the actual pretrained Kronos financial foundation model to rank US equities by expected forward return. Establish whether its cross-sectional signal adds value over simple baselines; do not assume the paper's price-sequence RankIC establishes stock-selection ability. Research only; never submit trades or access brokerage write endpoints.

## Sources and model contract
- Paper: https://arxiv.org/abs/2508.02739
- Upstream: https://github.com/shiyu-coder/Kronos
- Default checkpoint: https://huggingface.co/NeoQuasar/Kronos-base
- Tokenizer: https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base
- Pin repository commit, model/tokenizer revisions and dependencies. Verify compatibility, supported context length, license, and preprocessing against the pinned implementation. Load actual weights; never replace inference with an LLM's guesses. A smaller compatible checkpoint is permitted for smoke tests and must be identified separately.

## Default scope (configurable)
- Universe: S&P 500, with a configurable ticker list and a 10-symbol smoke-test mode. Include point-in-time membership and delisted names in historical tests where available; otherwise explicitly flag survivorship bias.
- Frequency: completed daily exchange-session bars; lookback: 256 bars; horizons: 5 and 20 trading sessions.
- Sampling: 100 paths per symbol for research runs, 10 for smoke tests; seed configurable; temperature 1.0 and top-p 0.9 as initial experimental settings, not optimized values. Compare sampling budgets 1, 10, 50, 100 and larger if feasible.
- Runtime: Python, PyTorch, pandas, NumPy, SciPy, pytest; prefer CUDA, support CPU/MPS when compatible. Use batching and cache immutable inputs. Do not silently shrink the universe or sample count when resource constrained.

## Data pipeline
1. Implement a pluggable market-data provider. Use an authorized source, record provider, timestamp, exchange, currency and adjustment policy. Obtain OHLCVA: open, high, low, close, volume, amount (quote-currency turnover). Use actual turnover where available; if missing, follow the upstream missing-field policy or explicitly label an approximation and test its effect. Never treat close times volume as exact turnover.
2. Use consistent corporate-action adjustments for price history and evaluation labels; document volume adjustment and whether returns include dividends. Do not use future-known adjustments or membership to introduce leakage. Keep data as-of the prediction cutoff.
3. Validate chronological ordering, unique timestamps, positive prices, nonnegative volume/turnover, OHLC bounds, exchange holidays and missing sessions. Exclude incomplete bars. Log exclusions; do not silently forward-fill prices or invent trades.
4. Construct future timestamps using the exchange calendar (not calendar-day increments). Fit normalization exclusively to the historical context, following Kronos preprocessing. Persist raw and processed data with a manifest.

## Inference and ranking
- Use the upstream KronosTokenizer, Kronos and KronosPredictor interfaces where appropriate. Generate future OHLCVA sequences with the correct timestamps. Verify actual model limits and input schema before running.
- IMPORTANT: the high-level predictor may average multiple samples internally. Inspect pinned code. To estimate distributions, retain each independent decoded trajectory before averaging, or use repeated sample_count=1 calls with independent RNG draws and batch them when possible. Never interpret an averaged forecast as a collection of paths.
- For stock i, cutoff t, horizon H, and sample j, compute r[i,j,H] = predicted_close[i,j,H] / last_observed_close[i] - 1. Rank descending by mean_j(r[i,j,H]), separately for each horizon. Use deterministic tie handling. Do not rank by nominal price or confuse predicted rank with measured RankIC.
- Also compute median return, empirical 5th/95th percentiles, probability of positive return, volatility and maximum drawdown per path. Label all probabilities and quantiles model-implied; report actual sample count and Monte Carlo standard error. Use a fixed disclosed random seed scheme.
- Output full universe ranking and top/bottom 20 summary. Risk-adjusted ranking may be offered separately, never silently substituted for expected-return ranking. Do not imply independent asset paths represent a valid joint portfolio distribution.

## Evaluation
Use rolling chronological, out-of-sample walk-forward evaluation. Confirm the checkpoint's documented pretraining cutoff; avoid overlapping it when making clean out-of-sample claims. Keep validation and untouched test sets separate; purge overlapping labels across splits. Use only completed predictions whose realized horizon has elapsed.
- Daily cross-sectional RankIC = Spearman(predicted expected returns, realized returns) across the same eligible symbols and horizon. Use average ranks for ties, report undefined cases and coverage.
- Report mean RankIC, standard deviation, RankICIR (mean/sample standard deviation, unannualized), positive IC rate, MAE, directional accuracy, top-minus-bottom realized return spread, and uncertainty intervals accounting for overlapping horizons (e.g., block bootstrap). Do not calculate RankIC on a single stock's time sequence and present it as cross-sectional.
- Compare against momentum, short-term reversal, historical mean and a zero-return baseline (constant scores yield undefined RankIC); optionally LightGBM with identical data splits. Compare pretrained versus randomly initialized architecture only if a fair trained-from-scratch experiment is feasible.
- Optional hypothetical portfolio simulation: include realistic execution lag, transaction costs, turnover, liquidity, borrow costs if shorting, and benchmark returns. Keep separate from forecasting metrics. No live orders.
- Report failure cases and negative results; do not claim an edge based on one run or on relative improvements alone.

## Deliverables and implementation
Suggested layout: `src/data/`, `src/inference/`, `src/ranking/`, `src/evaluation/`, `configs/`, `tests/`, `outputs/`, `README.md`, `pyproject.toml`. Provide CLI commands `fetch`, `rank`, `backtest`, `report` with configurable as-of date, universe, horizons, samples, device and output path. Supply a reproducible setup and smoke-test command. Store credentials in environment variables; never commit secrets.

Each run writes a manifest (cutoff, provider, revisions, seed, device, sampling parameters, requested/actual coverage), forecasts/paths (Parquet), full rankings (CSV), and a Markdown/HTML report. Include ticker, as-of timestamp, last close, forecast horizon, expected return, rank, percentile interval, upside probability, samples and status. Persist realized outcomes separately for evaluation. Do not overwrite historical forecasts.

## Acceptance criteria
- Actual pretrained inference succeeds on a small universe; tests prove raw paths are retained and aggregation is correct.
- Unit tests cover ranking, ties, RankIC, no-lookahead windows, missing bars, exchange calendar, corporate actions, and sample statistics. Use synthetic fixtures only for tests, never as live results.
- Full-universe run or explicit resource-limited coverage report; reproducible historical evaluation with baseline comparison and data-leakage checks.
- Report clearly distinguishes model output, observed market data, hypothetical examples and missing results. If weights, data or runtime are unavailable, report the blocker and exact commands attempted; never fabricate a forecast.
