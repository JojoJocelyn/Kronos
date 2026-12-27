# AGENTS.md — Kronos BTC, ETH and ARB Forecasting

## Mission
Build a reproducible Python research application using actual pretrained Kronos weights to forecast Bitcoin (BTC), Ethereum (ETH) and Arbitrum's ARB token. Produce probabilistic future OHLCVA trajectories, not just a single price. Evaluate whether forecasts are accurate and calibrated out of sample. Research only; no live trading or order submission.

## Sources and model contract
- Paper: https://arxiv.org/abs/2508.02739
- Upstream: https://github.com/shiyu-coder/Kronos
- Model: https://huggingface.co/NeoQuasar/Kronos-base
- Tokenizer: https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base
- Example market-data API: https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints
- Pin code commit, model/tokenizer revisions and dependencies; verify license, context limits and preprocessing. Start zero-shot, without fine-tuning. Use actual model weights, never substitute language-model estimates. Do not assume ARB was explicitly included in pretraining.

## Default scope (configurable)
- Assets: BTC, ETH, ARB; spot markets with consistent quote currency (prefer USD or USDT, label which; do not silently equate them). Use an authorized exchange/provider available in the user's region. Record venue and pair; no silent venue switching.
- Primary run: 256 completed hourly candles, forecast next 24 hours and 7 days (24 and 168 steps). Secondary experiment: 256 completed daily candles, next 7 and 30 UTC days. Treat long autoregressive horizons as experimental and validate model limits. Optional 5-minute short-horizon experiment.
- Initial research budget: 200 independent paths per asset and configuration; smoke test: 10. Compare 1, 10, 50, 100, 200 and 1,000 samples when feasible. Initial temperature 1.0, top-p 0.9; tune only on validation data. Record actual sample count and seed.
- Python/PyTorch, pandas, NumPy, SciPy, pytest; prefer GPU, support compatible CPU/MPS. Cache data, batch paths, and report resource limitations rather than silently altering settings.

## Data collection and candles
1. Retrieve historical OHLCVA candles. Crypto trades continuously: define fixed half-open intervals [start,end) in UTC. Open = first trade, close = last trade, high/low = extremes, volume = base-asset quantity, amount = quote-currency turnover. Use complete candles only. Daily boundaries default to midnight UTC.
2. Validate pair, venue, timestamp alignment, unique ascending records, missing bars, OHLC constraints, positive prices and nonnegative volume/amount. Do not invent trades or interpolate missing candles without a documented experimental policy. Use exact turnover when available and explicitly document missing-field handling according to upstream.
3. Keep all assets on compatible clocks and data cutoffs. For ARB account for shorter history and listing dates; do not manufacture older data. Store provider, retrieval time, bar start/end and last completed close. Distinguish live quote from completed candle close.
4. Build future timestamps by advancing the configured interval, including weekends and holidays. Use only historical input for normalization. If evaluating a price-threshold event, match the source, pair, resolution timestamp and settlement definition exactly.

## Inference and sampling
- Load compatible Kronos and KronosTokenizer once. Use KronosPredictor or a verified lower-level implementation. Confirm horizon and context behavior with the pinned code; do not assume arbitrary horizons are reliable.
- IMPORTANT: high-level predictor may average samples internally. For trajectory distributions, verify and retain each decoded path before averaging, or run independent sample_count=1 predictions, efficiently batched where supported. Preserve temporal dependence inside each path. Never compute quantiles from one averaged trajectory.
- Store arrays with explicit dimensions [asset, sample, future_step, feature] or equivalent partitioned tables. Record random seed, sampling settings and whether filtering (top-p/top-k) changes the learned distribution.
- Validate generated OHLC consistency and nonnegative values. Report violation rates; if enforcing constraints, preserve raw outputs and distinguish constrained results. No silent clipping or repair.

## Forecast outputs
For each asset and horizon provide:
- Last observed completed close and UTC timestamp; model-implied mean and median terminal price, expected return, empirical 5th/25th/75th/95th percentile prices, probability of ending above current close, and probability of ending below it.
- Time-indexed mean/median curves, quantile fan chart and a readable subset of sampled OHLC/close trajectories. All valid paths contribute to statistics; label any display subsampling.
- Model-implied probability of maximum drawdown exceeding 5%, 10% and configurable thresholds. Compute running-peak drawdown per path including the initial price.
- Configurable price event queries: terminal P(close at H > K) and barrier P(max future high >= K), downside P(min future low <= K). Count matching paths divided by actual sample count. For exact contractual resolution use the specified price source and boundary, not an arbitrary candle. Report Monte Carlo standard errors; tail estimates with few hits are unreliable. Model probabilities are not guarantees or calibrated real-world probabilities without validation.
- Do not infer a valid BTC/ETH/ARB joint distribution from independently generated paths. Relative-performance or portfolio risk requires an explicitly validated dependence model.

## Backtesting and baselines
Use chronological walk-forward forecasting on data after the documented checkpoint pretraining cutoff where possible, with separate validation and untouched test periods and purged overlapping labels. Persist timestamped forecasts before attaching realized outcomes. No future data in historical windows, normalization or parameter selection.
- Compare against last-price persistence, historical drift/random walk, historical-volatility Monte Carlo or bootstrap, and optionally GARCH for volatility. Use identical cutoffs and horizons. Do not assume complex models outperform baselines.
- Point metrics: MAE, RMSE, return error, directional accuracy; report per asset and horizon. Distribution metrics: CRPS or sample-based equivalent, quantile/pinball loss, empirical interval coverage and interval width. For binary threshold events use Brier score, log loss with documented numerical clipping, reliability diagrams and calibration error. Evaluate raw and calibrated models separately; train calibration only on earlier data.
- Evaluate sampling budget versus runtime and forecast quality. Report Monte Carlo variability separately from model forecast errors; use block bootstrap or other dependence-aware uncertainty estimates for overlapping windows.
- Optional prediction-market experiment: compare historical model-implied event probabilities with contemporaneous contract quotes on matched resolved financial events. Respect exact rules and timestamp alignment, account for bid/ask and missing quotes, and compare Brier/log loss. No claim of mispricing based solely on a model-market discrepancy.
- Explicit limitations: news, on-chain activity, funding rates, liquidation data and other external variables are not native inputs. Regime shifts and long-horizon error accumulation may dominate; more samples do not remove systematic model bias.

## Deliverables and implementation
Suggested structure: `src/data/`, `src/inference/`, `src/forecast/`, `src/evaluation/`, `configs/`, `tests/`, `outputs/`, `README.md`, `pyproject.toml`. Provide CLI commands `fetch`, `forecast`, `event-probability`, `backtest`, `report`; configure pairs, intervals, cutoff, horizons, samples, device, thresholds and seeds. Include setup, smoke-test and reproduction instructions. Keep credentials in environment variables and out of logs/version control.

Write immutable run manifests (provider, pairs, timestamps, model revisions, device, parameters, coverage), raw sampled paths (Parquet), per-horizon forecast summary (CSV/JSON) and Markdown/HTML report with charts. Persist realized data separately. Include warnings for missing data, invalid paths, reduced sample counts and uncertain calibration.

## Acceptance criteria
- Actual pretrained inference produces independently retained trajectories for BTC, ETH and ARB or a clearly identified blocker for a specific asset.
- Tests verify UTC candle boundaries, no lookahead, reproducible seed handling, correct terminal versus barrier event calculations, quantiles, drawdowns, and missing-data behavior.
- Demonstrate a chronological evaluation with baseline comparison and honest calibration reporting, not just an attractive forecast plot.
- Never fabricate prices, model predictions, historical accuracy or probability estimates. If model/data/runtime access fails, report the exact blocker and attempted commands. Synthetic fixtures are allowed only for tests and must be labeled.

## Optional next phase
Only after zero-shot evaluation, investigate crypto-specific fine-tuning, on-chain or news feature fusion and dependence modeling as separate controlled ablations. Do not modify the pretrained baseline or claim these extensions are implemented unless verified.
