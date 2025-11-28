# local-ai-stack/bench/benchmark.py
"""Tokens/sec, latency, peak VRAM, and a batch-size sweep for a model+quant.

Batching comparison: throughput on a GPU is usually bound by how well the
batch fills the cores, so tokens/sec rises with batch size until VRAM (weights
+ KV cache * batch) runs out. The sweep runs the same prompt at batch sizes
1,2,4,8, records per-batch throughput and peak VRAM, and stops early on OOM so
one run tells you the useful batch size for this card. Left padding is used so
generated tokens align across the batch.
"""

import time

import torch

from serve.loader import load_model

PROMPT = "Explain how a transformer attention layer works, briefly."


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _mib(n):
    return n / (1024 ** 2)


def _run_batch(model, tok, batch, max_new_tokens, warmup, iters):
    prompts = [PROMPT] * batch
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)

    for _ in range(warmup):
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=max_new_tokens)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    lat, toks = [], 0
    new_per_seq = max_new_tokens
    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=max_new_tokens)
        _sync()
        lat.append(time.perf_counter() - t0)
        toks += new_per_seq * batch  # generated tokens across the batch

    total = sum(lat)
    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    return {
        "batch": batch,
        "latency_s_mean": total / iters,
        "tokens_per_s": toks / total,
        "vram_peak_mib": _mib(peak),
    }


def bench(model_id, quant=None, max_new_tokens=128, warmup=1, iters=3,
          batch_sizes=(1, 2, 4, 8)):
    model, tok = load_model(model_id, quant=quant)
    model.eval()
    weights_vram = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    rows = []
    for b in batch_sizes:
        try:
            rows.append(_run_batch(model, tok, b, max_new_tokens, warmup, iters))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"batch": b, "error": "OOM"})
            break  # bigger batches will also OOM

    return {
        "model": model_id,
        "quant": quant,
        "vram_weights_mib": _mib(weights_vram),
        "batches": rows,
    }


if __name__ == "__main__":
    import sys
    r = bench(sys.argv[1], quant=(sys.argv[2] if len(sys.argv) > 2 else None))
    print(r)
