"""Forecast scoring. Distribution metrics are computed on simple returns (pred/p0 - 1) so they
are comparable across assets; price-unit MAE/RMSE are reported per asset."""
import numpy as np
from scipy.optimize import minimize

QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
LOGLOSS_CLIP = 1e-4  # probabilities clipped to [1e-4, 1-1e-4] before log loss


def crps_sample(samples: np.ndarray, y: float) -> float:
    """Sample CRPS = E|X-y| - 0.5 E|X-X'| (exact for the empirical distribution)."""
    x = np.sort(samples)
    n = x.size
    term1 = np.abs(x - y).mean()
    # E|X-X'| = 2/n^2 * sum_i (2i - n - 1) x_(i), i = 1..n
    term2 = 2.0 / n ** 2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * x)
    return float(term1 - 0.5 * term2)


def pinball(samples, y, qs=QUANTILES) -> float:
    """Mean pinball loss over the quantile levels."""
    q = np.quantile(samples, qs)
    d = y - q
    return float(np.mean(np.maximum(np.array(qs) * d, (np.array(qs) - 1) * d)))


def interval(samples, level):
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return lo, hi


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(p, y):
    p = np.clip(np.asarray(p, float), LOGLOSS_CLIP, 1 - LOGLOSS_CLIP)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p, y, bins=10):
    """Per-bin (mean forecast, observed frequency, count) and expected calibration error."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "mean_p": float(p[m].mean()), "freq": float(y[m].mean()), "count": int(m.sum())})
            ece += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return rows, float(ece)


def fit_platt(p, y):
    """Logistic recalibration on logit(p): returns (a, b). Fit only on earlier (validation) data."""
    z = np.log(np.clip(p, LOGLOSS_CLIP, 1 - LOGLOSS_CLIP) / (1 - np.clip(p, LOGLOSS_CLIP, 1 - LOGLOSS_CLIP)))
    y = np.asarray(y, float)

    def nll(w):
        q = 1 / (1 + np.exp(-(w[0] * z + w[1])))
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    return tuple(minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead").x)


def apply_platt(p, ab):
    a, b = ab
    p = np.clip(p, LOGLOSS_CLIP, 1 - LOGLOSS_CLIP)
    return 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))


def block_bootstrap_mean_ci(x, block, n_boot=2000, level=0.95, seed=0):
    """Moving-block bootstrap CI of the mean of a serially dependent series (e.g. overlapping-window losses)."""
    x = np.asarray(x, float)
    n = len(x)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(x.mean()), float(lo), float(hi)
