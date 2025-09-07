# local-ai-stack/bench/benchmark.py
"""Tokens/sec and latency for a model+quant."""

import time

import torch

from serve.loader import load_model

PROMPT = "Explain how a transformer attention layer works, briefly."


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench(model_id, quant=None, max_new_tokens=128, warmup=1, iters=3):
    model, tok = load_model(model_id, quant=quant)
    model.eval()
    inputs = tok(PROMPT, return_tensors="pt").to(model.device)

    for _ in range(warmup):
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=max_new_tokens)

    lat = []
    toks = 0
    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens)
        _sync()
        lat.append(time.perf_counter() - t0)
        toks += out.shape[-1] - inputs["input_ids"].shape[-1]

    total = sum(lat)
    return {
        "model": model_id,
        "quant": quant,
        "latency_s_mean": total / iters,
        "tokens_per_s": toks / total,
    }


if __name__ == "__main__":
    import sys
    r = bench(sys.argv[1], quant=(sys.argv[2] if len(sys.argv) > 2 else None))
    print(r)
