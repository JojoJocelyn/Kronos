"""Kronos sampling that keeps every path and computes each stock's history only once.

Upstream `auto_regressive_inference` (model/kronos.py, commit 67b630e) re-runs the whole context for
every path at every step and then averages the paths. Here the context runs once per stock; all of
its paths attend to that single cached prefix plus their own generated bars. This is exact only while
context + horizon <= max_context (no rolling window), which `sample_paths` enforces.
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.kronos import Kronos, KronosTokenizer, calc_time_stamps, top_k_top_p_filtering  # noqa: E402

FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_cfg: dict, device: str):
    """Load the pinned weights. token=False: the repos are public, so ignore any stale local HF token."""
    tokenizer = KronosTokenizer.from_pretrained(model_cfg["tokenizer_repo"], revision=model_cfg["tokenizer_revision"],
                                                token=False)
    model = Kronos.from_pretrained(model_cfg["model_repo"], revision=model_cfg["model_revision"], token=False)
    return tokenizer.eval().to(device), model.eval().to(device)


def path_uniforms(seed: int, ticker: str, cutoff: str, n_samples: int, pred_len: int) -> np.ndarray:
    """Random numbers [sample, step, 2] that depend only on (seed, ticker, cutoff).

    A stock's paths therefore do not depend on its batch, and the first k of n paths equal a k-path run.
    """
    digest = hashlib.sha256(f"{seed}|{ticker}|{cutoff}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "big"))
    return rng.random((n_samples, pred_len, 2))


def sample_token(logits, u, T, top_k, top_p):
    """Inverse-CDF draw from upstream's filtered distribution. logits [N, V], u [N] in [0, 1) -> [N, 1]."""
    logits = logits / T
    if top_k > 0 or top_p < 1.0:
        logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    cdf = F.softmax(logits, dim=-1).cumsum(dim=-1)
    # cap u so float32 rounding can never select past the last token that has nonzero probability
    target = u.clamp(max=1 - 1e-6).unsqueeze(-1) * cdf[:, -1:]
    return (cdf <= target).sum(dim=-1, keepdim=True)


def _heads(attn, x):
    return x.view(x.size(0), x.size(1), attn.n_heads, attn.head_dim).transpose(1, 2)


def _rope(x, start, inv_freq):
    t = torch.arange(start, start + x.size(2), device=x.device).type_as(inv_freq)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    return x * emb.cos() + torch.cat((-x2, x1), dim=-1) * emb.sin()


def _attend(q, prefix, own, B, S):
    """One-token queries q [B*S, h, 1, d] over a shared prefix [B, h, L, d] and each path's own [B*S, h, i, d]."""
    h, d = q.size(1), q.size(3)
    q_by_stock = q.reshape(B, S, h, d).transpose(1, 2)
    prefix_scores = (q_by_stock @ prefix[0].transpose(-1, -2)).transpose(1, 2)  # [B, S, h, L]
    own_scores = (q @ own[0].transpose(-1, -2)).reshape(B, S, h, -1)
    w = torch.softmax(torch.cat([prefix_scores, own_scores], dim=-1) / math.sqrt(d), dim=-1)
    L = prefix[0].size(2)
    out = (w[..., :L].transpose(1, 2) @ prefix[1]).transpose(1, 2)
    out = out + (w[..., L:].reshape(B * S, h, 1, -1) @ own[1]).reshape(B, S, h, d)
    return out.reshape(B * S, 1, h * d)


def _run_context(model, pre, post, stamp):
    """Full causal pass over the context [B, L]. Returns hidden states and per-layer (k, v)."""
    x = model.embedding([pre, post]) + model.time_emb(stamp)
    cache = []
    for layer in model.transformer:
        a, h = layer.self_attn, layer.norm1(x)
        q = _rope(_heads(a, a.q_proj(h)), 0, a.rotary.inv_freq)
        k = _rope(_heads(a, a.k_proj(h)), 0, a.rotary.inv_freq)
        v = _heads(a, a.v_proj(h))
        cache.append((k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.out_proj(out.transpose(1, 2).reshape(x.shape))
        x = x + layer.ffn(layer.norm2(x))
    return model.norm(x), cache


def _run_step(model, pre, post, stamp, prefix, own, pos, B, S):
    """One new token per path [B*S, 1] at position `pos`; appends to `own` in place."""
    x = model.embedding([pre, post]) + model.time_emb(stamp)
    for i, layer in enumerate(model.transformer):
        a, h = layer.self_attn, layer.norm1(x)
        q = _rope(_heads(a, a.q_proj(h)), pos, a.rotary.inv_freq)
        k = _rope(_heads(a, a.k_proj(h)), pos, a.rotary.inv_freq)
        own[i] = _append(own[i], k, _heads(a, a.v_proj(h)))
        x = x + a.out_proj(_attend(q, prefix[i], own[i], B, S))
        x = x + layer.ffn(layer.norm2(x))
    return model.norm(x)


def _append(kv, k, v):
    return (k, v) if kv is None else (torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2))


@torch.no_grad()
def sample_normalized(tokenizer, model, x, x_stamp, y_stamp, u, T, top_k, top_p):
    """x [B, L, 6] normalized and clipped, u [B, S, H, 2] -> paths [B, S, H, 6], still normalized."""
    B, L, _ = x.shape
    S, H = u.size(1), u.size(2)
    u = u.reshape(B * S, H, 2)
    per_path = lambda t: t.repeat_interleave(S, dim=0)  # noqa: E731

    pre, post = tokenizer.encode(x, half=True)
    hidden, prefix = _run_context(model, pre, post, x_stamp)
    cross = model.dep_layer.cross_attn
    # Upstream's s2 query has length 1, so its rotary embedding is the identity: no rotation here.
    cross_prefix = (_heads(cross, cross.k_proj(hidden)), _heads(cross, cross.v_proj(hidden)))
    empty = cross_prefix[0].new_zeros(B * S, cross.n_heads, 0, cross.head_dim)
    cross_own = (empty, empty)
    own = [None] * len(prefix)
    last, pre, post, y_stamp = per_path(hidden[:, -1:]), per_path(pre), per_path(post), per_path(y_stamp)

    for i in range(H):
        s1 = sample_token(model.head(last)[:, -1], u[:, i, 0], T, top_k, top_p)
        q = _heads(cross, cross.q_proj(model.embedding.emb_s1(s1)))
        ctx = model.dep_layer.norm(last + cross.out_proj(_attend(q, cross_prefix, cross_own, B, S)))
        s2 = sample_token(model.head.cond_forward(ctx)[:, -1], u[:, i, 1], T, top_k, top_p)
        pre, post = torch.cat([pre, s1], dim=1), torch.cat([post, s2], dim=1)
        if i < H - 1:
            last = _run_step(model, s1, s2, y_stamp[:, i:i + 1], prefix, own, L + i, B, S)
            cross_own = _append(cross_own, _heads(cross, cross.k_proj(last)), _heads(cross, cross.v_proj(last)))

    decoded = [tokenizer.decode([pre[j:j + S], post[j:j + S]], half=True)[:, -H:].cpu() for j in range(0, B * S, S)]
    return torch.stack(decoded).numpy()


def sample_paths(tokenizer, model, contexts: list[pd.DataFrame], tickers: list[str], future_dates: pd.DatetimeIndex,
                 cutoff: str, n_samples: int, seed: int, device: str, T=1.0, top_k=0, top_p=0.9, max_context=512,
                 clip=5.0):
    """Sample paths for one batch of stocks sharing a cutoff.

    contexts: equal-length DataFrames with `date` + FEATURES, ending at the cutoff bar.
    Returns (paths [stock, sample, step, feature] in price units, fraction of inputs clipped per stock).
    """
    if len({len(c) for c in contexts}) != 1:
        raise ValueError("all context windows must have equal length")
    H = len(future_dates)
    if len(contexts[0]) + H > max_context:
        raise ValueError(f"lookback {len(contexts[0])} + horizon {H} exceeds max_context {max_context}")

    raw = np.stack([c[FEATURES].to_numpy(np.float32) for c in contexts])
    if not np.isfinite(raw).all():
        raise ValueError("context windows contain missing or non-finite values")
    mean, std = raw.mean(axis=1, keepdims=True), raw.std(axis=1, keepdims=True)
    z = (raw - mean) / (std + 1e-5)
    clip_rate = (np.abs(z) > clip).mean(axis=(1, 2))
    x_stamp = np.stack([calc_time_stamps(c["date"].reset_index(drop=True)).to_numpy(np.float32) for c in contexts])
    y_stamp = np.repeat(calc_time_stamps(pd.Series(future_dates)).to_numpy(np.float32)[None], len(contexts), axis=0)
    u = np.stack([path_uniforms(seed, t, cutoff, n_samples, H) for t in tickers]).astype(np.float32)

    to_t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    paths = sample_normalized(tokenizer, model, to_t(np.clip(z, -clip, clip)), to_t(x_stamp), to_t(y_stamp), to_t(u),
                              T, top_k, top_p)
    return paths * (std[:, None] + 1e-5) + mean[:, None], clip_rate
