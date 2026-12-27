"""Baseline close-price path generators. Each takes only the context closes (history up to the cutoff).

All return close paths [S, H]; persistence returns S identical paths.
"""
import numpy as np


def _log_returns(closes):
    return np.diff(np.log(closes))


def persistence(closes, horizon, n, rng):
    return np.full((n, horizon), closes[-1])


def drift_random_walk(closes, horizon, n, rng):
    """Gaussian random walk in log price with the context's mean and std of log returns."""
    r = _log_returns(closes)
    steps = rng.normal(r.mean(), r.std(ddof=1), size=(n, horizon))
    return closes[-1] * np.exp(np.cumsum(steps, axis=1))


def hist_vol_mc(closes, horizon, n, rng):
    """Zero-drift Gaussian random walk with the context's historical volatility."""
    r = _log_returns(closes)
    steps = rng.normal(0.0, r.std(ddof=1), size=(n, horizon))
    return closes[-1] * np.exp(np.cumsum(steps, axis=1))


def block_bootstrap(closes, horizon, n, rng, block=24):
    """Stationary-ish moving-block bootstrap of context log returns (keeps short-range dependence)."""
    r = _log_returns(closes)
    block = min(block, len(r))
    n_blocks = int(np.ceil(horizon / block))
    starts = rng.integers(0, len(r) - block + 1, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :horizon]
    return closes[-1] * np.exp(np.cumsum(r[idx], axis=1))


def garch_mc(closes, horizon, n, rng):
    """GARCH(1,1) with constant mean on percent log returns, simulated forward."""
    from arch import arch_model

    r = 100 * _log_returns(closes)
    res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
    mu, omega, alpha, beta = (res.params[k] for k in ["mu", "omega", "alpha[1]", "beta[1]"])
    sigma2 = np.full(n, res.conditional_volatility[-1] ** 2)
    eps = np.full(n, r[-1] - mu)
    out = np.empty((n, horizon))
    for t in range(horizon):
        sigma2 = omega + alpha * eps ** 2 + beta * sigma2
        eps = np.sqrt(sigma2) * rng.standard_normal(n)
        out[:, t] = mu + eps
    return closes[-1] * np.exp(np.cumsum(out / 100, axis=1))


BASELINES = {
    "persistence": persistence,
    "drift_rw": drift_random_walk,
    "hist_vol_mc": hist_vol_mc,
    "block_bootstrap": block_bootstrap,
    "garch": garch_mc,
}
