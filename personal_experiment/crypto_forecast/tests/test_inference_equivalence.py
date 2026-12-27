"""Real-model checks (downloads pinned Kronos-small weights; CPU). Inputs are SYNTHETIC random-walk candles."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.inference import kronos_paths as kp
from model.kronos import KronosPredictor

CFG = {"model": {"model_repo": "NeoQuasar/Kronos-small", "model_revision": "901c26c1332695a2a8f243eb2f37243a37bea320",
                 "tokenizer_repo": "NeoQuasar/Kronos-Tokenizer-base",
                 "tokenizer_revision": "0e0117387f39004a9016484a186a908917e22426"}}
L, H, S = 64, 12, 4


@pytest.fixture(scope="module")
def setup():
    tok, model = kp.load_model(CFG, "cpu")
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, L)))
    t = pd.date_range("2026-01-01", periods=L, freq="1h", tz="UTC")
    ctx = pd.DataFrame({"open_time": t, "open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                        "volume": rng.uniform(1, 2, L)})
    ctx["amount"] = ctx["volume"] * c
    fut = pd.date_range(t[-1] + pd.Timedelta("1h"), periods=H, freq="1h", tz="UTC")
    return tok, model, ctx, fut


def test_mean_of_retained_paths_equals_upstream_average(setup):
    tok, model, ctx, fut = setup
    paths, _ = kp.sample_paths(tok, model, [ctx], [fut], H, S, seed=5, device="cpu", paths_per_batch=S)
    torch.manual_seed(5)
    up = KronosPredictor(model, tok, device="cpu", max_context=512).predict(
        ctx[kp.FEATURES], ctx["open_time"].reset_index(drop=True), pd.Series(fut), H,
        T=1.0, top_k=0, top_p=0.9, sample_count=S, verbose=False)
    assert paths.shape == (1, S, H, 6)
    np.testing.assert_allclose(paths[0].mean(axis=0), up.to_numpy(), rtol=1e-4, atol=1e-3)
    assert not np.allclose(paths[0, 0], paths[0, 1])  # paths are genuinely distinct


def test_same_seed_reproduces_and_prefix_equals_shorter_horizon(setup):
    tok, model, ctx, fut = setup
    a, _ = kp.sample_paths(tok, model, [ctx], [fut], H, S, seed=9, device="cpu")
    b, _ = kp.sample_paths(tok, model, [ctx], [fut], H, S, seed=9, device="cpu")
    np.testing.assert_array_equal(a, b)
    short, _ = kp.sample_paths(tok, model, [ctx], [fut[:4]], 4, S, seed=9, device="cpu")
    # causal tokenizer decoder + same RNG stream: first 4 steps of the 12-step run == 4-step run
    np.testing.assert_allclose(a[:, :, :4], short, rtol=1e-4, atol=1e-4)


def test_kv_cache_hidden_states_match_full_recompute(setup):
    tok, model, ctx, fut = setup
    torch.manual_seed(0)
    s1 = torch.randint(0, 2 ** model.s1_bits, (2, 40))
    s2 = torch.randint(0, 2 ** model.s2_bits, (2, 40))
    stamp = torch.tensor(kp.calc_time_stamps(pd.Series(pd.date_range("2026-01-01", periods=40, freq="1h", tz="UTC")))
                         .to_numpy(np.float32))[None].repeat(2, 1, 1)
    with torch.no_grad():
        _, full = model.decode_s1(s1, s2, stamp)
        caches = [[] for _ in model.transformer]
        outs = []
        for start, end in [(0, 30)] + [(t, t + 1) for t in range(30, 40)]:  # prefill then one token at a time
            h = model.embedding([s1[:, start:end], s2[:, start:end]]) + model.time_emb(stamp[:, start:end])
            pos = torch.arange(start, end)
            for layer, cache in zip(model.transformer, caches):
                h = kp._block_step(layer, h, pos, cache, causal=end - start > 1)
            outs.append(model.norm(h))
    np.testing.assert_allclose(torch.cat(outs, 1).numpy(), full.numpy(), rtol=1e-4, atol=1e-4)


def test_kv_cache_paths_match_reference_loop(setup):
    tok, model, ctx, fut = setup
    ref, _ = kp.sample_paths(tok, model, [ctx], [fut], H, S, seed=11, device="cpu", kv_cache=False)
    kv, _ = kp.sample_paths(tok, model, [ctx], [fut], H, S, seed=11, device="cpu", kv_cache=True)
    np.testing.assert_allclose(kv, ref, rtol=1e-4, atol=1e-3)
