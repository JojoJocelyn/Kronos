"""Sampler checks with the real pinned Kronos-base weights on CPU. Price inputs are SYNTHETIC random walks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.inference import sampler
import model.kronos as upstream

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text())
L, H, S = 64, 6, 4
CUTOFF, SEED = "2025-03-31", 7
TICKERS = ["AAA", "BBB"]


def make_context(seed, scale=1.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, L)))
    open_ = close * np.exp(rng.normal(0, 0.005, L))
    df = pd.DataFrame({"date": pd.bdate_range(end=CUTOFF, periods=L), "open": open_,
                       "high": np.maximum(open_, close) * 1.005, "low": np.minimum(open_, close) * 0.995,
                       "close": close, "volume": rng.uniform(1e6, 2e6, L)})
    df["amount"] = df["volume"] * df["close"]
    df[["open", "high", "low", "close"]] *= scale
    df["volume"] /= scale
    return df


FUTURE = pd.bdate_range("2025-04-01", periods=H)
CONTEXTS = [make_context(1), make_context(2)]


@pytest.fixture(scope="module")
def loaded():
    return sampler.load_model(CFG["model"], "cpu")


def draw(loaded, contexts=CONTEXTS, tickers=TICKERS, n=S):
    return sampler.sample_paths(*loaded, contexts, tickers, FUTURE, CUTOFF, n, SEED, "cpu")[0]


def test_mean_of_paths_equals_upstream_predictor(loaded, monkeypatch):
    """Run upstream's own code, feeding it the same random numbers, and compare with the mean of our paths."""
    u = np.stack([sampler.path_uniforms(SEED, t, CUTOFF, S, H) for t in TICKERS]).reshape(-1, H, 2)
    draws = iter(torch.from_numpy(u[:, i, k].astype(np.float32)) for i in range(H) for k in range(2))
    monkeypatch.setattr(upstream, "sample_from_logits", lambda logits, temperature, top_k, top_p, sample_logits:
                        sampler.sample_token(logits, next(draws), temperature, top_k, top_p))
    tokenizer, model = loaded
    expected = upstream.KronosPredictor(model, tokenizer, device="cpu").predict_batch(
        [c[sampler.FEATURES] for c in CONTEXTS], [c["date"] for c in CONTEXTS], [pd.Series(FUTURE)] * 2, H,
        T=1.0, top_k=0, top_p=0.9, sample_count=S, verbose=False)
    paths = draw(loaded)
    assert paths.shape == (2, S, H, 6)
    for i in range(2):
        np.testing.assert_allclose(paths[i].mean(axis=0), expected[i].to_numpy(), rtol=1e-4)
    assert len(np.unique(paths[0, :, -1, 3])) == S  # distinct paths, not copies of an average


def test_paths_do_not_depend_on_batch_or_sample_budget(loaded):
    full = draw(loaded)
    np.testing.assert_allclose(draw(loaded, CONTEXTS[1:], TICKERS[1:])[0], full[1], rtol=1e-4)
    np.testing.assert_allclose(draw(loaded, n=2), full[:, :2], rtol=1e-4)


def test_later_split_adjustment_does_not_change_predicted_returns(loaded):
    """A split after the cutoff rescales the whole window by a constant; predicted returns must not move."""
    before, after = CONTEXTS[0], make_context(1, scale=0.25)
    r = [draw(loaded, [c], ["AAA"])[0, :, :, 3] / c["close"].iloc[-1] - 1 for c in (before, after)]
    np.testing.assert_allclose(r[0], r[1], atol=1e-4)


def test_sample_token_matches_filtered_probabilities():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    u = torch.linspace(0, 1, 100_001)[:-1]
    tokens = sampler.sample_token(logits.repeat(len(u), 1), u, 1.0, 0, 0.9).squeeze(-1)
    freq = torch.bincount(tokens, minlength=4) / len(u)
    # top_p=0.9 keeps the first three tokens (0.95 mass) and renormalizes
    np.testing.assert_allclose(freq.numpy(), np.array([0.5, 0.3, 0.15, 0.0]) / 0.95, atol=1e-3)


def test_rejects_windows_beyond_model_context(loaded):
    with pytest.raises(ValueError, match="exceeds max_context"):
        sampler.sample_paths(*loaded, CONTEXTS, TICKERS, FUTURE, CUTOFF, S, SEED, "cpu", max_context=L)
