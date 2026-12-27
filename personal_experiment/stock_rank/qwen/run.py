"""Score prompts with Qwen3-8B (official 4-bit MLX build), greedy, thinking off. Resumable: one line per report.

Usage: .venv-qwen/bin/python -m qwen.run
"""
import json
import re
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate

OUT = Path(__file__).resolve().parents[1] / "outputs" / "qwen"
MODEL = ("Qwen/Qwen3-8B-MLX-4bit", "383413e909f3bc5303ce195ebbdf0339c5a1a2a3")


def parse(text):
    """The JSON answer, or None; an invalid answer is recorded as invalid, never guessed."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        return d if -1 <= float(d["score"]) <= 1 else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def main():
    model, tok = load(snapshot_download(MODEL[0], revision=MODEL[1]))
    path = OUT / "trial_answers.jsonl"
    done = {json.loads(x)["ticker"] for x in path.read_text().splitlines()} if path.exists() else set()
    for r in json.loads((OUT / "trial_prompts.json").read_text()):
        if r["ticker"] in done:
            continue
        ids = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, enable_thinking=False)
        t0, text = time.time(), ""
        for x in stream_generate(model, tok, ids, max_tokens=400):
            text += x.text
        a = {"ticker": r["ticker"], "tokens": len(ids), "seconds": round(time.time() - t0, 1),
             "peak_gb": round(x.peak_memory, 1), "answer": parse(text), "raw": text}
        with open(path, "a") as f:
            f.write(json.dumps(a) + "\n")
        print(json.dumps({k: v for k, v in a.items() if k != "raw"}), flush=True)


if __name__ == "__main__":
    main()
