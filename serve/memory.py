# local-ai-stack/serve/memory.py
"""VRAM-aware load/unload plus KV-cache growth control.

KV-cache fix: transformers caches keys/values per request. If a caller reuses
a past_key_values across calls, or generate() is handed an ever-growing cache,
VRAM climbs request over request until OOM even though weights never change.
We (a) never persist a cache between requests, (b) cap generation length so a
single call cannot balloon the cache, and (c) sample free VRAM before/after to
report drift so a leak is visible instead of a 3am OOM.
"""

import gc

import torch


def free_vram(index=0):
    free, total = torch.cuda.mem_get_info(index)
    return free, total


def unload(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def load_guarded(load_fn, *args, min_free_bytes=0, **kwargs):
    if torch.cuda.is_available():
        free, _ = free_vram()
        if free < min_free_bytes:
            raise MemoryError(f"only {free} bytes free, need {min_free_bytes}")
    return load_fn(*args, **kwargs)


class VramTracker:
    """Sample free VRAM around a request and flag drift."""

    def __init__(self, index=0, drift_warn_bytes=256 * 1024 * 1024):
        self.index = index
        self.warn = drift_warn_bytes
        self.baseline = None

    def mark(self):
        self.baseline, _ = free_vram(self.index)
        return self.baseline

    def drift(self):
        if self.baseline is None:
            return 0
        now, _ = free_vram(self.index)
        return self.baseline - now  # positive => VRAM was consumed and not freed


def generate_capped(model, tokenizer, inputs, max_new_tokens=256, **gen_kwargs):
    """Bounded generation with cache reclaimed after the call.

    use_cache stays on for speed within the call, but we do not return or
    reuse past_key_values, and we empty_cache after so the KV buffers from this
    request do not accumulate into the next one.
    """
    gen_kwargs.setdefault("use_cache", True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kwargs)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
