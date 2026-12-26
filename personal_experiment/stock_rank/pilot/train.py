"""Step 2-3: fine-tune the last 3 Kronos-base layers with scaling and loss that cannot leak the future.

Mean and std come from the 90 history bars only, and only the 20 future bars are scored.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pilot.data import CFG, FUTURE, HISTORY, OUT, TRAIN_END, VAL_END, VAL_START, Panel
from src.inference import sampler as s

CLIP = CFG["model"]["clip"]


def windows(p, start, label_end, stride):
    ok = p.complete(HISTORY, FUTURE) & p.member
    i, j = np.where(ok)
    keep = (p.dates[i] >= start) & (p.dates[np.minimum(i + FUTURE, len(p.dates) - 1)] < label_end) & ((i + j) % stride == 0)
    return np.stack([i[keep], j[keep]], axis=1)


def make_batch(p, stamps, idx, device):
    rows = idx[:, :1] + np.arange(-HISTORY + 1, FUTURE + 1)
    x = p.x[rows, idx[:, 1:]].astype(np.float32)
    mean, std = x[:, :HISTORY].mean(1, keepdims=True), x[:, :HISTORY].std(1, keepdims=True)
    z = np.clip((x - mean) / (std + 1e-5), -CLIP, CLIP)
    return torch.from_numpy(z).to(device), torch.from_numpy(stamps[rows]).to(device)


def losses(tokenizer, model, z, stamp, trained_rotation=False):
    """Cross-entropy of coarse (s1) and fine (s2) tokens on future bars only.

    s2 is computed as at inference time: causal, and without the rotary shift upstream's one-token query drops.
    trained_rotation=True instead uses upstream's training-time layer, for comparison.
    """
    with torch.no_grad():
        pre, post = tokenizer.encode(z, half=True)
    s1_logits, h = model.decode_s1(pre[:, :-1], post[:, :-1], stamp[:, :-1])
    a = model.dep_layer.cross_attn
    q, k, v = a.q_proj(model.embedding.emb_s1(pre[:, 1:])), a.k_proj(h), a.v_proj(h)
    q, k, v = s._heads(a, q), s._heads(a, k), s._heads(a, v)
    if trained_rotation:
        q, k = s._rope(q, 0, a.rotary.inv_freq), s._rope(k, 0, a.rotary.inv_freq)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(h.shape)
    s2_logits = model.head.cond_forward(model.dep_layer.norm(h + a.out_proj(out)))
    ce = lambda lg, t: F.cross_entropy(lg[:, -FUTURE:].reshape(-1, lg.size(-1)), t[:, -FUTURE:].reshape(-1))  # noqa: E731
    return ce(s1_logits, pre[:, 1:]), ce(s2_logits, post[:, 1:])


@torch.no_grad()
def evaluate(tokenizer, model, p, stamps, idx, device, **kw):
    model.eval()
    r = [[float(v) for v in losses(tokenizer, model, *make_batch(p, stamps, idx[i:i + 64], device), **kw)]
         for i in range(0, len(idx), 64)]
    return np.mean(r, axis=0).round(4).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--per-round", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--layers", type=int, default=3)
    a = ap.parse_args()
    device = s.pick_device()
    p = Panel()
    stamps = s.calc_time_stamps(pd.Series(p.dates)).to_numpy(np.float32)
    train = windows(p, pd.Timestamp("2010-01-01"), TRAIN_END, stride=5)
    rng = np.random.default_rng(CFG["sampling"]["seed"])
    val = rng.permutation(windows(p, VAL_START, VAL_END, stride=1))[:3200]
    print(f"train windows {len(train)}, validation sample {len(val)}", flush=True)

    torch.manual_seed(CFG["sampling"]["seed"])
    tokenizer, model = s.load_model(CFG["model"], device)
    model.requires_grad_(False)
    parts = [*model.transformer[-a.layers:], model.norm, model.dep_layer, model.head]
    for part in parts:
        part.requires_grad_(True)
    params = [w for w in model.parameters() if w.requires_grad]
    log = [{"step": 0, "val_loss_s1_s2": evaluate(tokenizer, model, p, stamps, val, device)}]
    print(log[0], "with upstream training-time s2 layer:",
          evaluate(tokenizer, model, p, stamps, val, device, trained_rotation=True), flush=True)

    steps = a.rounds * a.per_round // a.batch
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.03, div_factor=10)
    order = np.concatenate([rng.permutation(len(train)) for _ in range(steps * a.batch // len(train) + 1)])
    best, t0, running = sum(log[0]["val_loss_s1_s2"]), time.time(), []
    for n in range(steps):
        model.train()
        l1, l2 = losses(tokenizer, model, *make_batch(p, stamps, train[order[n * a.batch:(n + 1) * a.batch]], device))
        loss = (l1 + l2) / 2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        running.append(loss.detach())
        if (n + 1) % 500 == 0 or n + 1 == steps:
            v = evaluate(tokenizer, model, p, stamps, val, device)
            log.append({"step": n + 1, "train_loss": round(float(torch.stack(running).mean()), 4), "val_loss_s1_s2": v,
                        "minutes": round((time.time() - t0) / 60, 1)})
            running = []
            if sum(v) < best:
                best = sum(v)
                torch.save({k: w.cpu() for k, w in model.state_dict().items()}, OUT / "pilot_best.pt")
                log[-1]["saved"] = True
            print(f"{n + 1}/{steps}", log[-1], flush=True)
            (OUT / "train_log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))


if __name__ == "__main__":
    main()
