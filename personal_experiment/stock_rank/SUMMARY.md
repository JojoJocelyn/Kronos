# Can Kronos rank US stocks? Wrap-up

Work done 2026-12-24 to 2026-12-26. Research only; no trading.

## Conclusion

**No. Neither the original Kronos-base nor a lightly fine-tuned version showed a reliable ability to rank S&P 500 stocks.**

- **Original Kronos** mostly bets that prices return to their recent average. It adds no reliable value over a one-line
  version of that rule, and its predicted moves are far too large.
- **Fine-tuning** fixed the oversized predictions, but ranking stayed at chance level.
- **LightGBM**, a small standard model, found only a faint signal in the same prices, not clearly above zero.

Recommendation: stop using Kronos for stock ranking and skip the full fine-tuning.

## How to read the numbers

- **RankIC**: how well predicted ranks match actual ranks. 0 is random, 1 is perfect; 0.03-0.05 is generally considered good.
- **Range**: plausible range for the average. If it includes 0, luck can't be ruled out.
- **Average miss**: typical gap between predicted and actual return, in percentage points.
- **Simple rule**: favor stocks trading below their recent average price.

## What was tested

All RankIC values are for 5 trading days ahead. "48 dates" means weekly dates from 2024-07-05 to 2025-05-30.

| # | Test | Stocks x dates | RankIC | Finding |
|---|---|---|---|---|
| 1 | Original Kronos, 5 paths | 20 x 1 (2026-11-25) | 0.56 | A lucky date; test 2 averaged 0.07 |
| 2 | History of 64 / 128 / 256 days, 10 paths | 20 x 48 | -0.01 / 0.00 / 0.07 | Simple rule: 0.03 / 0.07 / 0.07 |
| 3 | Original Kronos, 256 days, 10 paths | ~480 x 48 | 0.023 | Simple rule: 0.011. Just missed the preset bar |
| 4 | LightGBM, trained on 2010 to mid-2024 | ~480 x 48 | 0.026 (range -0.012 to 0.073) | Faint, unproven |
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

## Limits

- One market and one year, used for all the 48-date tests. That year also chose which fine-tuned version to keep.
- Prices came only from Yahoo and weren't cross-checked. For test 3, 22 of 517 companies were missing. For training,
  258 of 857 had no data and 28 were dropped because the name didn't match, so training leans toward survivors.
- 10 paths are too few for the fine-tuned model: two 5-path runs agree only 0.21. A little skill could be hidden. A rough
  estimate is that RankIC would still be below 0.02 with many more paths.
- Only the last 3 layers were fine-tuned. Training all of Kronos-base was not tried.
- Trading costs were not included.
- **The 2025-07 to 2026-12 period is mostly, not fully, unseen.** Test 1 looked at 20 stocks on 2026-11-25 and their results
  through 2026-12-24. Leave those dates out of any future final test.

## Not built from the original spec

Alpaca data source, exchange-calendar support, dividend-inclusive returns, the `fetch/rank/backtest/report` commands,
run manifests and portfolio simulation. The results didn't justify them.

## If you come back to this

1. Walk-forward LightGBM over about 450 weeks, to learn whether past prices can rank stocks at all. Quick to run.
2. Compare fine-tuned Kronos with a simple volatility model at predicting how much stocks move.
3. Add non-price data such as earnings before trying a bigger model.

## Files

| What | Where |
|---|---|
| Tests 1-2: scripts, results | `experiments/`, `outputs/smoke_5path/`, `outputs/lookback_study/` |
| Test 3: scripts, results | `run_validation.py`, `score_validation.py`, `robustness_validation.py`, `outputs/sp500_validation/` |
| Tests 4-5: scripts, results | `pilot/`, `outputs/pilot/` |
| Pass rules written in advance | `DECISION_RULE.md` in `outputs/sp500_validation/` and `outputs/pilot/` |
| Fine-tuned model | `outputs/pilot/pilot_best.pt` |

`outputs/` is ignored by git, so back it up if you want to keep it. Run scripts from `stock_rank/`.
