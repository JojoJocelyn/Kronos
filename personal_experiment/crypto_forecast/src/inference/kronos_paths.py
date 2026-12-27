"""Kronos sampling that RETAINS every trajectory.

Upstream `auto_regressive_inference` (model/kronos.py, commit 67b630e) averages the
`sample_count` decoded paths (`np.mean(preds, axis=1)`) before returning, so quantiles
computed from KronosPredictor output would describe one averaged path. This module
replicates the same loop step-for-step but returns all paths with shape
[series, sample, step, feature]. tests/test_inference_equivalence.py checks that the mean
of our paths equals upstream's output for the same seed.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.kronos import Kronos, KronosTokenizer, calc_time_stamps, sample_from_logits  # noqa: E402

FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def pick_device(requested: str = "auto") -> str:
    """auto = CUDA if present, else CPU. MPS is deliberately skipped: on an M1 Pro (torch 2.5.1) the
    KV-cached loop ran 4-30x slower and erratically on MPS vs CPU, likely from per-shape kernel
    recompilation as the cache grows. Pass --device mps to use it anyway."""
    if requested != "auto":
        return requested
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model(cfg: dict, device: str):
    """Load the pinned tokenizer and model once. Public repos: token=False avoids a stale local token."""
    m = cfg["model"]
    tokenizer = KronosTokenizer.from_pretrained(m["tokenizer_repo"], revision=m["tokenizer_revision"], token=False)
    model = Kronos.from_pretrained(m["model_repo"], revision=m["model_revision"], token=False)
    tokenizer.eval().to(device)
    model.eval().to(device)
    return tokenizer, model


def normalize(x: np.ndarray, clip: float):
    """Upstream normalization: per-series mean/std over the context only, then clip."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    z = (x - mean) / (std + 1e-5)
    clip_rate = float((np.abs(z) > clip).mean())
    return np.clip(z, -clip, clip), mean, std, clip_rate


@torch.no_grad()
def _sample_normalized(tokenizer, model, x, x_stamp, y_stamp, pred_len, n_samples, T, top_k, top_p, max_context, clip):
    """Same algorithm as upstream auto_regressive_inference, without the final mean over samples.

    x: [B, L, 6] normalized; x_stamp: [B, L, 5]; y_stamp: [B, pred_len, 5]. Returns [B, S, pred_len, 6].
    """
    x = torch.clip(x, -clip, clip)
    B = x.size(0)
    x = x.unsqueeze(1).repeat(1, n_samples, 1, 1).reshape(-1, x.size(1), x.size(2))
    x_stamp = x_stamp.unsqueeze(1).repeat(1, n_samples, 1, 1).reshape(-1, x_stamp.size(1), x_stamp.size(2))
    y_stamp = y_stamp.unsqueeze(1).repeat(1, n_samples, 1, 1).reshape(-1, y_stamp.size(1), y_stamp.size(2))

    pre, post = tokenizer.encode(x, half=True)
    L = x.size(1)
    full_stamp = torch.cat([x_stamp, y_stamp], dim=1)
    for i in range(pred_len):
        cur = L + i
        start = max(0, cur - max_context)  # identical to upstream's rolling buffer
        s1_logits, context = model.decode_s1(pre[:, start:cur], post[:, start:cur], full_stamp[:, start:cur].contiguous())
        s_pre = sample_from_logits(s1_logits[:, -1, :], temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
        s2_logits = model.decode_s2(context, s_pre)
        s_post = sample_from_logits(s2_logits[:, -1, :], temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
        pre = torch.cat([pre, s_pre], dim=1)
        post = torch.cat([post, s_post], dim=1)

    total = L + pred_len
    start = max(0, total - max_context)
    z = tokenizer.decode([pre[:, start:total].contiguous(), post[:, start:total].contiguous()], half=True)
    z = z[:, -pred_len:, :]
    return z.reshape(B, n_samples, pred_len, z.size(-1)).cpu().numpy()


def _rope(x, pos, inv_freq):
    """Rotary embedding at absolute positions `pos` (same formula as module.RotaryPositionalEmbedding)."""
    freqs = torch.einsum("i,j->ij", pos.type_as(inv_freq), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[None, None]
    x1, x2 = x.chunk(2, dim=-1)
    return x * emb.cos() + torch.cat((-x2, x1), dim=-1) * emb.sin()


def _block_step(layer, x, pos, cache, causal):
    """One TransformerBlock on new tokens x [B, n, d] at positions `pos`, appending rotated K/V to `cache`."""
    att = layer.self_attn
    B, n, _ = x.shape
    h = layer.norm1(x)
    q = att.q_proj(h).view(B, n, att.n_heads, att.head_dim).transpose(1, 2)
    k = att.k_proj(h).view(B, n, att.n_heads, att.head_dim).transpose(1, 2)
    v = att.v_proj(h).view(B, n, att.n_heads, att.head_dim).transpose(1, 2)
    q, k = _rope(q, pos, att.rotary.inv_freq), _rope(k, pos, att.rotary.inv_freq)
    if cache:
        k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
    cache[:] = [k, v]
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    x = x + att.out_proj(o.transpose(1, 2).contiguous().view(B, n, -1))
    return x + layer.ffn(layer.norm2(x))


@torch.no_grad()
def _sample_normalized_kv(tokenizer, model, x, x_stamp, y_stamp, pred_len, n_samples, T, top_k, top_p, max_context, clip):
    """Same sampling as `_sample_normalized` with a KV cache: only the new token runs through the
    transformer each step. Exact (up to float rounding) because self-attention is causal and, with
    lookback + horizon <= max_context, no token ever leaves the window, so positions are stable.
    Verified against the reference loop in tests/test_inference_equivalence.py."""
    x = torch.clip(x, -clip, clip)
    B, L = x.size(0), x.size(1)
    full_stamp = torch.cat([x_stamp, y_stamp], dim=1)
    caches = [[] for _ in model.transformer]

    def forward_tokens(s1, s2, stamp, start):
        h = model.embedding([s1, s2]) + model.time_emb(stamp)
        pos = torch.arange(start, start + s1.size(1), device=s1.device)
        for layer, cache in zip(model.transformer, caches):
            h = _block_step(layer, h, pos, cache, causal=(s1.size(1) > 1))
        return model.norm(h)

    # The context is identical for every sample of a series: encode + prefill once per series,
    # then copy to n_samples rows in upstream's order (row = series * n_samples + sample).
    pre, post = tokenizer.encode(x, half=True)
    context = forward_tokens(pre, post, x_stamp, 0)  # prefill: positions 0..L-1
    rep = lambda t: t.repeat_interleave(n_samples, dim=0)  # noqa: E731
    pre, post, context, full_stamp = rep(pre), rep(post), rep(context), rep(full_stamp)
    for cache in caches:
        cache[:] = [rep(cache[0]), rep(cache[1])]
    for i in range(pred_len):
        s1_logits = model.head(context[:, -1:, :])
        s_pre = sample_from_logits(s1_logits[:, -1, :], temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
        s2_logits = model.decode_s2(context, s_pre)
        s_post = sample_from_logits(s2_logits[:, -1, :], temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
        pre, post = torch.cat([pre, s_pre], dim=1), torch.cat([post, s_post], dim=1)
        if i < pred_len - 1:
            cur = L + i
            new = forward_tokens(s_pre, s_post, full_stamp[:, cur:cur + 1], cur)
            context = torch.cat([context, new], dim=1)

    z = tokenizer.decode([pre.contiguous(), post.contiguous()], half=True)[:, -pred_len:, :]
    return z.reshape(B, n_samples, pred_len, z.size(-1)).cpu().numpy()


def sample_paths(tokenizer, model, contexts: list[pd.DataFrame], future_times: list[pd.DatetimeIndex], pred_len: int,
                 n_samples: int, seed: int, device: str, T=1.0, top_k=0, top_p=0.9, max_context=512, clip=5.0,
                 paths_per_batch=100, kv_cache=False):
    """Sample `n_samples` independent paths per context window.

    contexts: DataFrames with open_time + FEATURES, all the same length.
    Returns (paths [B, S, H, 6] in price units, info dict).
    Each series gets its own seed (seed + series index) so a series' paths don't depend on
    which other series share the batch; paths are generated in chunks of `paths_per_batch`.
    """
    if len({len(c) for c in contexts}) != 1:
        raise ValueError("all context windows must have equal length")
    if len(contexts[0]) + pred_len > max_context:
        raise ValueError(f"lookback {len(contexts[0])} + horizon {pred_len} exceeds max_context {max_context}")

    out, clip_rates = [], []
    t0 = time.time()
    for b, (ctx, fut) in enumerate(zip(contexts, future_times)):
        x = ctx[FEATURES].to_numpy(np.float32)
        z, mean, std, clip_rate = normalize(x, clip)
        clip_rates.append(clip_rate)
        xs = calc_time_stamps(ctx["open_time"].reset_index(drop=True)).to_numpy(np.float32)
        ys = calc_time_stamps(pd.Series(fut)).to_numpy(np.float32)
        to_t = lambda a: torch.from_numpy(a[None]).to(device)  # noqa: E731
        torch.manual_seed(seed + b)
        chunks, remaining = [], n_samples
        while remaining > 0:
            n = min(paths_per_batch, remaining)
            fn = _sample_normalized_kv if kv_cache else _sample_normalized
            chunks.append(fn(tokenizer, model, to_t(z), to_t(xs), to_t(ys), pred_len, n,
                             T, top_k, top_p, max_context, clip)[0])
            remaining -= n
        paths = np.concatenate(chunks, axis=0) * (std + 1e-5) + mean
        out.append(paths)
    info = {"seconds": time.time() - t0, "input_clip_rate": clip_rates, "device": device,
            "n_samples": n_samples, "paths_per_batch": paths_per_batch, "seed": seed, "kv_cache": kv_cache,
            "seed_rule": "torch.manual_seed(seed + series_index) before each series"}
    return np.stack(out, axis=0), info
