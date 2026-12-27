# Can AI models rank US stocks? Results of all tests

Work done 2026-12-24 to 2026-12-26. Research only; no trading.

## Conclusion

**No model tested is good enough to pick stocks. Only LightGBM, a small standard model, showed a steady edge, and it is
probably too thin to survive trading costs.**

| Model | What it reads | Verdict |
|---|---|---|
| Kronos-base, original and fine-tuned | Prices, volume | No reliable ranking ability |
| TimesFM 3.0 (Google) | Closing prices | Looked good for one year at 20 days, then failed on 2011-2024 |
| Chronos-3 base (Amazon) | Closing prices | No reliable ranking ability |
| **LightGBM, prices only** | Prices, volume | **Small edge: RankIC 0.024 over 2014-2025, above zero in 11 of 12 years** |
| LightGBM, prices + company financials | Prices, volume, SEC filings | About the same; financials added nothing clear |
| Qwen3-8B | Quarterly report text, financial ranks | Uses the text, but no sign of predicting returns; the sample is too small to tell |

- **Bigger models did not help.** The small model that trains in minutes did best.
- **One good year proves little.** Kronos and TimesFM each looked promising at first; longer or cleaner tests removed it.
- **Crypto:** none of Kronos, TimesFM or Chronos-3 beat "the price won't change" for Bitcoin, Ethereum or Arbitrum.

Recommendation: do not trade on any of these. Price-only LightGBM is the baseline any new idea has to beat.

## How to read the numbers

- **RankIC**: how well predicted ranks match actual ranks. 0 is random, 1 is perfect; 0.03-0.05 is generally considered good.
- **Range**: plausible range for the average. If it includes 0, luck can't be ruled out.
- **Average miss**: typical gap between predicted and actual return, in percentage points.
- **Top minus bottom 50**: average return of the 50 best-ranked stocks minus the 50 worst-ranked, before trading costs.
- **Simple rule**: favor stocks trading below their recent average price.

# Part 1: Kronos

## What was tested

All RankIC values are for 5 trading days ahead. "48 dates" means weekly dates from 2024-07-05 to 2025-05-30.

| # | Test | Stocks x dates | RankIC | Finding |
|---|---|---|---|---|
| 1 | Original Kronos, 5 paths | 20 x 1 (2026-11-25) | 0.56 | A lucky date; test 2 averaged 0.07 |
| 2 | History of 64 / 128 / 256 days, 10 paths | 20 x 48 | -0.01 / 0.00 / 0.07 | Simple rule: 0.03 / 0.07 / 0.07 |
| 3 | Original Kronos, 256 days, 10 paths | ~480 x 48 | 0.023 | Simple rule: 0.011. Just missed the preset bar |
| 4 | LightGBM, trained on 2010 to mid-2024 | ~480 x 48 | 0.026 (range -0.012 to 0.073) | Unproven here; see test 8 |
| 5a | Original Kronos, 90 days, 10 paths | ~480 x 48 | 0.024 (range -0.012 to 0.054) | Baseline for 5b |
| 5b | Fine-tuned Kronos (last 3 layers), 90 days | ~480 x 48 | -0.003 (range -0.018 to 0.010) | Failed the ranking test |

Ranges in this table are 90%. In test 3, what Kronos added beyond the simple rule was 0.036, with a 97.5% range of
-0.001 to 0.071. The preset bar needed the whole range above zero. It had passed (0.004 to 0.071) until two tickers with
bad data were removed.

### Before and after fine-tuning (tests 5a and 5b, 5 days)

| | Original | Fine-tuned | Simple guess |
|---|---|---|---|
| Average miss | 4.6 points | 3.5 points | 3.3 (assume no change) |
| Direction right | 49.4% | 50.9% | 53.4% (always "up") |
| Actual result inside the 10 paths' range | 46% | 72% | about 82% if calibrated |
| Rank correlation with the simple rule | 0.70 | -0.09 | |

## Why Kronos did poorly

Measured:
- It leaned on one idea: with 256 days of history, its ranking had a 0.94 correlation with the simple rule.
- Its predicted moves were too large and too confident. More paths reduce sampling noise, not these errors.

Likely, not proven:
- Training may have taught a false shortcut. If each window is rescaled using its own future bars, "below average now"
  really does imply "rises later" in training. One of this repo's fine-tuning scripts does this
  (`finetune_csv/finetune_base_model.py:125`); the pretraining code is not public here. The habit disappeared after
  fine-tuning with corrected scaling, which fits this explanation but doesn't prove it.
- It sees only price, volume and dates: no earnings, news or interest rates.
- Past prices of large US stocks may simply hold little rankable signal.

## What did work

- **A faster sampler** (`src/inference/sampler.py`): about 0.9 s per stock at 100 paths, versus 267 s for the upstream loop
  on this Mac (both timed while memory was tight). It keeps every path, and its average matches upstream's predictor.
- **Corrected fine-tuning** (`pilot/train.py`): about 1 hour on the Mac, with tests that no future prices leak in.
- **More realistic uncertainty** after fine-tuning. This might help estimate how much a stock could move, but it hasn't
  been compared with a simple volatility model.

# Part 2: Newer models, financials and reports

Each pass rule was written before its test was run, with two exceptions: Qwen's 5-report trial was only a setup check and had
no rule, and the Kronos crypto forecasts already existed when that rule was written.

## Test 6: TimesFM 3.0 and Chronos-3 on the same year

As published, no tuning. Input: split-adjusted dollar closes only, up to 512 days. Same ~480 stocks and 48 dates.

| | TimesFM 3.0 | Chronos-3 | Simple guess |
|---|---|---|---|
| RankIC, 5 days (97.5% range) | 0.023 (-0.005 to 0.055) | 0.014 (-0.025 to 0.057) | |
| RankIC, 5 days, after 2025-01-15 | 0.040 | 0.009 | |
| RankIC, 20 days (97.5% range) | 0.051 (0.012 to 0.108) | 0.017 (-0.052 to 0.081) | |
| Average miss, 5 days | 3.4 points | 3.3 points | 3.3 (no change) |
| Direction right, 5 days | 50.7% | 51.9% | 53.4% (always "up") |

- **Both failed** the 5-day pass rule.
- Log prices instead of dollars gave TimesFM a similar result (0.029 at 5 days). Not run for Chronos-3.
- For how much a stock will move, both were about as good as a formula using the past 60 days' volatility.

## Test 7: TimesFM on 2011 to 2024

Checks whether the 20-day result above holds in other years. 699 weekly dates, 2011-01-07 to 2024-05-24.

| | RankIC | 95% range |
|---|---|---|
| 20 days | 0.002 | -0.014 to 0.018 |
| 5 days | 0.003 | -0.005 to 0.012 |

**It did not hold.** By year, the 20-day RankIC ran from -0.049 (2016) to +0.086 (2017), and was positive in 7 of 14 years.
Ranking by "fell the most over the past month" scored 0.019 at 20 days on the same dates.

## Test 8: LightGBM with and without company financials

596 weekly dates, 2014 to 2025-05-30. Each year is scored by models trained only on earlier years. 19 financial measures come
from SEC filings (value, quality, growth, earnings surprise, safety) and are used only after the filing date.

| | Prices only | Prices + financials | Financials only |
|---|---|---|---|
| RankIC, 5 days (95% range) | 0.024 (0.013 to 0.035) | 0.027 (0.015 to 0.038) | 0.012 (0.003 to 0.020) |
| RankIC, 20 days (95% range) | 0.018 (0.000 to 0.033) | 0.022 (0.003 to 0.037) | 0.024 (0.008 to 0.039) |
| Top minus bottom 50, 5 days | 0.26% | 0.25% | 0.09% |
| Top 50 minus average stock, 5 days | 0.15% | 0.14% | |
| Top 50 replaced each week | 60% | 56% | |

- **Financials failed the pass rule.** They added 0.003 at 5 days (range -0.003 to 0.008) and 0.004 at 20 days (-0.011 to 0.018).
- **The price-only edge is real in this data but thin.** At 0.10% per trade, replacing 60% of the top 50 weekly costs about
  0.12% of the 0.15% gain.

## Test 9: Qwen3-8B reading quarterly reports

Official 4-bit version, run on the Mac. It scores whether a stock will beat or lag the average stock from the first open
after the report to the fifth close. Company names, tickers and dates are hidden; product names are not.

**First trial, 5 reports:** it quoted only the financial ranks, ignored the text, and scored every company positive.

**Second trial, 60 random companies**, 10-Q reports filed 2024-10-15 to 2024-11-20:

| | Ranks only | Text only | Both |
|---|---|---|---|
| Different scores used | 6 | 11 | 20 |
| Positive scores | 100% | 48% | 72% |
| Quotes really in the report | | 98% | 98% |
| Match with actual returns (rank correlation) | -0.12 | -0.10 | -0.07 |
| Beat or lag called correctly | 45% | 40% | 43% |

- Always guessing "lag" would have been right 55% of the time.
- **It passed its rule, narrowly** (at least 10 different text-only scores; it gave 11). The rule only asked whether Qwen
  uses the text and varies its scores, not whether it predicts returns.
- **60 reports can't settle prediction.** Luck alone gives about -0.25 to +0.25.
- The run was restarted after 6 reports, before any comparison with returns: the prompt's example score, -37, was being copied.
- Speed: 87 seconds per report for all three versions, so a year of about 1,450 reports would take about 35 hours. Not run,
  because even that would only reliably detect an effect larger than the 0.036 a published study found for the larger
  Qwen3-32B over days 1-5 (arXiv 2610.24268).

## Test 10: Bitcoin, Ethereum and Arbitrum

100 weekly dates, 2025-01-01 to 2026-11-25, daily Coinbase prices. Kronos forecasts come from `../crypto_forecast`.

| | No change | Chronos-3 | TimesFM 3.0 | Kronos |
|---|---|---|---|---|
| Average miss, 7 days | 7.5% | 7.6% | 7.7% | 20.3% |
| Average miss, 30 days | 17.8% | 18.6% | 18.8% | 38.2% |
| Direction right, 7 days | | 51.7% | 45.3% | 54.7% |
| Actual inside the 80% range, 7 days | 78% (volatility formula) | 77% | 79% | 26% |

Always guessing "down" was right 56.7% of the time at 7 days. Chronos-3 roughly tied with "no change"; TimesFM was slightly
but clearly worse; Kronos was far worse.

# Limits

- **Survivors are over-represented.** Many companies that failed or were bought have no Yahoo data: only 304 of about 500
  members are covered in early 2011. This can make results look better than they should, including LightGBM's edge.
- Prices came only from Yahoo and weren't cross-checked. For test 3, 22 of 517 companies were missing. For Kronos fine-tuning,
  258 of 857 had no data and 28 were dropped because the name didn't match.
- **The 48-date year was reused** for tests 2 to 6 and partly for test 8, so a good result there could be luck.
- TimesFM's training data may overlap the test years; its cutoff isn't fully published. Qwen3 was released in April 2025 and may
  remember 2024.
- Financials: 11 of 571 stocks have no SEC match, and market value is missing for a few, including Berkshire Hathaway and Visa.
- Kronos: 10 paths are too few for the fine-tuned model (two 5-path runs agree only 0.21), and only its last 3 layers were tuned.
- Trading costs are not included in any RankIC or return figure.
- **2025-07 to 2026-12 is kept as a final test period for stocks.** It is mostly unseen: test 1 looked at 20 stocks on 2026-11-25
  and their results through 2026-12-24, so leave those dates out.

# Not built from the original spec

Alpaca data source, exchange-calendar support, dividend-inclusive returns, the `fetch/rank/backtest/report` commands,
run manifests and portfolio simulation. The results didn't justify them.

# If you come back to this

1. Test price-only LightGBM with realistic trading costs and slower trading, then once on the unused period.
2. Get price data that includes failed companies; it is the biggest doubt about LightGBM's edge.
3. Test a larger language model on reports published after its release, on a rented GPU.

# Files

| What | Where |
|---|---|
| Tests 1-2: scripts, results | `experiments/`, `outputs/smoke_5path/`, `outputs/lookback_study/` |
| Test 3: scripts, results | `run_validation.py`, `score_validation.py`, `robustness_validation.py`, `outputs/sp500_validation/` |
| Tests 4-5: scripts, results | `pilot/`, `outputs/pilot/` |
| Tests 6, 7 and 10: scripts, results | `tsfm/`, `outputs/tsfm/` (crypto in `outputs/tsfm/crypto/`) |
| Test 8: scripts, results | `fundamentals/`, `outputs/fundamentals/` |
| Test 9: scripts, results | `qwen/`, `outputs/qwen/` |
| Predicted next to actual closing prices | `predicted_vs_actual.csv` in `outputs/pilot/`, `outputs/tsfm/` and `outputs/tsfm/crypto/` |
| Pass rules written in advance | `DECISION_RULE*.md` in each `outputs/` folder |
| Fine-tuned model | `outputs/pilot/pilot_best.pt` |

`outputs/` is ignored by git, so back it up if you want to keep it. Run scripts from `stock_rank/`.
Tests 6, 7 and 10 use the environment `.venv-tsfm`, Qwen uses `.venv-qwen`, everything else uses `.venv`. Downloading reports from
the SEC needs a contact email in the `SEC_CONTACT` environment variable.
