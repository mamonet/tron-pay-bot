# local-ai-stack/serve/memory.py
"""VRAM-aware load/unload."""

import gc

import torch


def free_vram(index=0):
    free, total = torch.cuda.mem_get_info(index)
    return free, total


def unload(model):
    """Drop a model and reclaim its VRAM."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_guarded(load_fn, *args, min_free_bytes=0, **kwargs):
    """Refuse to load if free VRAM is under a floor."""
    if torch.cuda.is_available():
        free, _ = free_vram()
        if free < min_free_bytes:
            raise MemoryError(f"only {free} bytes free, need {min_free_bytes}")
    return load_fn(*args, **kwargs)
