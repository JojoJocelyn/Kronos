"""Pilot leakage checks on SYNTHETIC prices, using the real weights on CPU."""
import numpy as np
import pandas as pd
import pytest
import torch

from pilot import data, train
from src.inference import sampler as s


class FakePanel:
    def __init__(self, n=150, k=2):
        rng = np.random.default_rng(0)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0))
        v = rng.uniform(1e6, 2e6, (n, k))
        self.x = np.stack([c, c * 1.01, c * 0.99, c, v, v * c], axis=-1)
        self.close, self.dates = self.x[..., 3], pd.bdate_range("2020-01-01", periods=n)
        self.member = np.ones((n, k), bool)
        self.stamps = s.calc_time_stamps(pd.Series(self.dates)).to_numpy(np.float32)

    complete = data.Panel.complete


def test_history_scaling_ignores_future_prices():
    a, b = FakePanel(), FakePanel()
    i = 100
    b.x[i + 1:] *= 3
    idx = np.array([[i, 0]])
    za, zb = (train.make_batch(p, p.stamps, idx, "cpu")[0].numpy() for p in (a, b))
    np.testing.assert_array_equal(za[:, :data.HISTORY], zb[:, :data.HISTORY])
    assert not np.allclose(za[:, data.HISTORY:], zb[:, data.HISTORY:])


def test_windows_exclude_missing_bars_and_labels_past_the_end():
    p = FakePanel()
    p.x[120, 0] = np.nan
    end = p.dates[140]
    w = train.windows(p, p.dates[0], end, stride=1)
    assert (p.dates[w[:, 0] + data.FUTURE] < end).all()
    assert not ((w[:, 1] == 0) & (w[:, 0] + data.FUTURE >= 120) & (w[:, 0] - data.HISTORY < 120)).any()
    assert (w[:, 1] == 1).any()


def test_training_token_probabilities_match_the_sampler():
    """The s1/s2 loss at the first future bar must equal the likelihood under the inference path."""
    tok, m = s.load_model(data.CFG["model"], "cpu")
    p = FakePanel()
    z, st = train.make_batch(p, p.stamps, np.array([[100, 0]]), "cpu")
    H = data.HISTORY
    with torch.no_grad():
        pre, post = tok.encode(z, half=True)
        s1, ctx = m.decode_s1(pre[:, :H], post[:, :H], st[:, :H])
        want1 = torch.nn.functional.cross_entropy(s1[:, -1], pre[:, H])
        want2 = torch.nn.functional.cross_entropy(m.decode_s2(ctx, pre[:, H:H + 1])[:, -1], post[:, H])
        old = train.FUTURE
        try:
            train.FUTURE = 1
            got = train.losses(tok, m, z[:, :H + 1], st[:, :H + 1])
        finally:
            train.FUTURE = old
    assert float(got[0]) == pytest.approx(float(want1), abs=1e-3)
    assert float(got[1]) == pytest.approx(float(want2), abs=1e-3)
