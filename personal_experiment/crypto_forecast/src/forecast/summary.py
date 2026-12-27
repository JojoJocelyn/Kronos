"""Statistics computed from retained sample paths. Paths: [sample, step, feature] in price units.

All probabilities = (# matching paths) / (actual sample count), with binomial Monte Carlo
standard error sqrt(p(1-p)/n). These are model-implied, not calibrated real-world probabilities.
"""
import numpy as np

F = {"open": 0, "high": 1, "low": 2, "close": 3, "volume": 4, "amount": 5}
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def mc_prob(hits: np.ndarray) -> dict:
    n = hits.size
    p = float(hits.mean())
    return {"p": p, "se": float(np.sqrt(p * (1 - p) / n)), "hits": int(hits.sum()), "n": int(n)}


def ohlc_violations(paths: np.ndarray) -> dict:
    """Rates of generated candles breaking OHLC/positivity constraints. Raw paths are never repaired."""
    o, h, l, c, v, a = (paths[..., i] for i in range(6))
    checks = {
        "high_below_max_open_close": h < np.maximum(o, c),
        "low_above_min_open_close": l > np.minimum(o, c),
        "high_below_low": h < l,
        "nonpositive_price": (paths[..., :4] <= 0).any(axis=-1),
        "negative_volume": v < 0,
        "negative_amount": a < 0,
    }
    any_v = np.zeros_like(h, dtype=bool)
    for m in checks.values():
        any_v |= m
    out = {k: float(m.mean()) for k, m in checks.items()}
    out["any_violation_candle_rate"] = float(any_v.mean())
    out["paths_with_any_violation"] = float(any_v.any(axis=-1).mean())
    return out


def max_drawdown(closes: np.ndarray, p0: float) -> np.ndarray:
    """Per-path maximum running-peak drawdown of [p0, close_1..close_H]. closes: [S, H] -> [S]."""
    series = np.concatenate([np.full((closes.shape[0], 1), p0), closes], axis=1)
    peak = np.maximum.accumulate(series, axis=1)
    return (1.0 - series / peak).max(axis=1)


def terminal_prob_above(paths, k, step):
    """P(close at step `step` (1-based) > k)."""
    return mc_prob(paths[:, step - 1, F["close"]] > k)


def barrier_prob_up(paths, k, step):
    """P(max generated high over steps 1..step >= k)."""
    return mc_prob(paths[:, :step, F["high"]].max(axis=1) >= k)


def barrier_prob_down(paths, k, step):
    """P(min generated low over steps 1..step <= k)."""
    return mc_prob(paths[:, :step, F["low"]].min(axis=1) <= k)


def summarize(paths: np.ndarray, p0: float, step: int, dd_thresholds, event_moves) -> dict:
    """Summary for horizon `step` (1-based, prefix of the generated paths)."""
    closes = paths[:, :step, F["close"]]
    term = closes[:, -1]
    q = np.quantile(term, QUANTILES)
    dd = max_drawdown(closes, p0)
    out = {
        "n_paths": int(paths.shape[0]),
        "horizon_steps": int(step),
        "last_close": float(p0),
        "mean_terminal": float(term.mean()),
        "median_terminal": float(np.median(term)),
        "expected_return": float(term.mean() / p0 - 1),
        "median_return": float(np.median(term) / p0 - 1),
        **{f"q{int(qq * 100):02d}_terminal": float(v) for qq, v in zip(QUANTILES, q)},
        "p_above_last_close": mc_prob(term > p0),
        "p_below_last_close": mc_prob(term < p0),
        "drawdown": {f"p_maxdd_gt_{t:.0%}": mc_prob(dd > t) for t in dd_thresholds},
        "events": {},
        "ohlc_violations": ohlc_violations(paths[:, :step]),
    }
    for m in event_moves:
        k = p0 * (1 + m)
        key = f"{m:+.0%}"
        out["events"][f"terminal_close_above_{key}"] = {"K": k, **terminal_prob_above(paths, k, step)}
        if m > 0:
            out["events"][f"touch_high_{key}"] = {"K": k, **barrier_prob_up(paths, k, step)}
        else:
            out["events"][f"touch_low_{key}"] = {"K": k, **barrier_prob_down(paths, k, step)}
    return out


def curves(paths: np.ndarray) -> dict:
    """Time-indexed mean/median/quantile curves of close: each array has length H."""
    c = paths[:, :, F["close"]]
    return {"mean": c.mean(0), "median": np.median(c, 0),
            **{f"q{int(q * 100):02d}": np.quantile(c, q, axis=0) for q in QUANTILES}}
