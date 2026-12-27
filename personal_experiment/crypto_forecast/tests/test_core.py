"""Unit tests on SYNTHETIC fixtures (not market data)."""
import numpy as np
import pandas as pd
import pytest

from src.data import candles
from src.evaluation import baselines, metrics
from src.forecast import summary


def synthetic_raw(n=300, start="2026-01-01", freq="1h", drop=()):
    t = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    c = 100 + np.arange(n, dtype=float)
    df = pd.DataFrame({"open_time": t, "open": c - 0.5, "high": c + 1, "low": c - 1, "close": c, "volume": 10.0})
    return df.drop(index=list(drop)).reset_index(drop=True)


# ---------- candles ----------

def test_incomplete_candle_dropped_and_half_open_interval():
    raw = synthetic_raw(5)
    # retrieved mid-way through the 5th hour: the 5th candle [04:00, 05:00) is not complete
    df = candles.finalize(raw, "1h", pd.Timestamp("2026-01-01 04:30", tz="UTC"))
    assert len(df) == 4
    assert (df["close_time"] - df["open_time"] == pd.Timedelta("1h")).all()
    # a candle closing exactly at retrieval time is complete
    df2 = candles.finalize(raw, "1h", pd.Timestamp("2026-01-01 05:00", tz="UTC"))
    assert len(df2) == 5


def test_daily_boundaries_are_utc_midnight():
    raw = synthetic_raw(3, freq="1D")
    df = candles.finalize(raw, "1d", pd.Timestamp("2026-01-10", tz="UTC"))
    rep = candles.validate(df, "1d")
    assert rep["aligned_to_interval"] and rep["utc"]
    shifted = df.copy()
    shifted["open_time"] += pd.Timedelta("1h")
    assert not candles.validate(shifted, "1d")["aligned_to_interval"]


def test_validate_flags_bad_ohlc_and_gaps():
    df = candles.finalize(synthetic_raw(10, drop=[4, 5]), "1h", pd.Timestamp("2027-01-01", tz="UTC"))
    df.loc[0, "high"] = df.loc[0, "low"] - 1
    rep = candles.validate(df, "1h")
    assert rep["ohlc_violations"] == 1
    assert rep["missing_bars"] == 2 and rep["gap_count"] == 1
    assert not rep["ok"]


def test_context_window_no_lookahead():
    df = candles.finalize(synthetic_raw(300), "1h", pd.Timestamp("2027-01-01", tz="UTC"))
    cutoff = pd.Timestamp("2026-01-10 12:00", tz="UTC")
    win = candles.context_window(df, cutoff, 100, "1h")
    assert win["close_time"].max() == cutoff  # last bar closes exactly at the cutoff
    assert (win["close_time"] <= cutoff).all()
    # a cutoff mid-candle excludes that still-open candle
    win2 = candles.context_window(df, cutoff + pd.Timedelta("30min"), 100, "1h")
    assert win2["close_time"].max() == cutoff


def test_context_window_rejects_gaps_and_short_history():
    df = candles.finalize(synthetic_raw(300, drop=[250]), "1h", pd.Timestamp("2027-01-01", tz="UTC"))
    with pytest.raises(ValueError, match="missing bars"):
        candles.context_window(df, df["close_time"].iloc[-1], 100, "1h")
    with pytest.raises(ValueError, match="need"):
        candles.context_window(df, df["close_time"].iloc[10], 100, "1h")


def test_halt_flat_policy_fills_flagged_flat_zero_volume_bars():
    df = candles.finalize(synthetic_raw(300, drop=[250, 251]), "1h", pd.Timestamp("2027-01-01", tz="UTC"))
    win = candles.context_window(df, df["close_time"].iloc[-1], 100, "1h", gap_policy="halt_flat", max_filled=6)
    assert len(win) == 100 and win["filled"].sum() == 2
    filled = win[win["filled"]]
    prev_close = df.loc[df["open_time"] < filled["open_time"].iloc[0], "close"].iloc[-1]
    assert (filled[["open", "high", "low", "close"]] == prev_close).all().all()
    assert (filled[["volume", "amount"]] == 0).all().all()
    assert not win.loc[~win["filled"]].isna().any().any()
    # real bars unchanged
    real = win[~win["filled"]].merge(df, on="open_time", suffixes=("", "_src"))
    assert np.allclose(real["close"], real["close_src"])
    with pytest.raises(ValueError, match="missing bars"):
        candles.context_window(df, df["close_time"].iloc[-1], 100, "1h", gap_policy="halt_flat", max_filled=1)


def test_future_times_continue_through_weekends():
    fri = pd.Timestamp("2026-01-02 23:00", tz="UTC")  # Friday
    fut = candles.future_open_times(fri, 48, "1h")
    assert fut[0] == pd.Timestamp("2026-01-03 00:00", tz="UTC")  # Saturday
    assert (np.diff(fut.asi8) == 3600 * 10**9).all()


# ---------- forecast summary ----------

def make_paths(closes):
    """[S, H] closes -> [S, H, 6] valid OHLCVA with high = close+1, low = close-1."""
    c = np.asarray(closes, float)
    return np.stack([c, c + 1, c - 1, c, np.ones_like(c), c], axis=-1)


def test_terminal_vs_barrier_events():
    # path A ends at 100 but touched 115 (high 116) mid-way; path B ends at 112
    p = make_paths([[105, 115, 100], [101, 106, 112]])
    assert summary.terminal_prob_above(p, 110, step=3)["p"] == 0.5  # only B ends above
    assert summary.barrier_prob_up(p, 110, step=3)["p"] == 1.0      # both highs reached >=110
    assert summary.barrier_prob_up(p, 110, step=1)["p"] == 0.0      # horizon prefix respected
    assert summary.barrier_prob_down(p, 99, step=3)["p"] == 0.5     # A's low 99 at step 3


def test_drawdown_includes_initial_price():
    # never rises above p0=100 then falls to 90: 10% drawdown from the initial price
    closes = np.array([[95.0, 90.0, 99.0]])
    assert summary.max_drawdown(closes, 100.0)[0] == pytest.approx(0.10)
    # rise to 120 then fall to 108: 10% from the running peak
    assert summary.max_drawdown(np.array([[120.0, 108.0]]), 100.0)[0] == pytest.approx(0.10)


def test_quantiles_and_probabilities_count_all_paths():
    closes = np.arange(1, 101, dtype=float)[:, None]  # 100 paths, terminal 1..100
    s = summary.summarize(make_paths(closes), p0=50.0, step=1, dd_thresholds=[0.05], event_moves=[0.1])
    assert s["n_paths"] == 100
    assert s["median_terminal"] == pytest.approx(50.5)
    assert s["q05_terminal"] == pytest.approx(np.quantile(closes, 0.05))
    assert s["p_above_last_close"]["p"] == 0.5 and s["p_below_last_close"]["p"] == 0.49
    assert s["p_above_last_close"]["se"] == pytest.approx(np.sqrt(0.25 / 100))


def test_ohlc_violations_reported_not_repaired():
    p = make_paths([[100.0, 101.0]])
    p[0, 1, 1] = 50.0  # high below close
    v = summary.ohlc_violations(p)
    assert v["high_below_max_open_close"] == 0.5
    assert v["paths_with_any_violation"] == 1.0
    assert p[0, 1, 1] == 50.0


# ---------- metrics / baselines ----------

def test_crps_matches_bruteforce_and_degenerate_case():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    brute = np.abs(x - 0.3).mean() - 0.5 * np.abs(x[:, None] - x[None, :]).mean()
    assert metrics.crps_sample(x, 0.3) == pytest.approx(brute)
    assert metrics.crps_sample(np.full(10, 2.0), 5.0) == pytest.approx(3.0)  # = MAE for a point forecast


def test_log_loss_is_clipped():
    assert np.isfinite(metrics.log_loss([0.0, 1.0], [1, 0]))


def test_baselines_use_only_given_history_and_are_seeded():
    closes = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 256)))
    for name, fn in baselines.BASELINES.items():
        a = fn(closes, 24, 50, np.random.default_rng(7))
        b = fn(closes, 24, 50, np.random.default_rng(7))
        assert a.shape == (50, 24) and np.allclose(a, b), name
