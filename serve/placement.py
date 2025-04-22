# local-ai-stack/serve/placement.py
"""Enforce and build CUDA placement, including multi-GPU spread.

Two jobs:
  - assert_on_cuda: fail loud if device_map offloaded weights to CPU/disk
    (silent fallback under VRAM pressure makes inference crawl).
  - balanced_device_map: split a model across all visible GPUs by free VRAM so
    a model that won't fit on one card still lands entirely on GPU. We pass
    per-device max_memory to accelerate and reserve a headroom slice per card
    for activations + KV cache, otherwise layers spill to CPU mid-load.
"""

import torch
from accelerate import infer_auto_device_map, init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM


def assert_on_cuda(model):
    devices = {p.device.type for p in model.parameters()}
    if not torch.cuda.is_available():
        raise RuntimeError("cuda not available; model is on CPU")
    offloaded = devices - {"cuda"}
    if offloaded:
        raise RuntimeError(f"model not fully on cuda, also on: {offloaded}")
    return True


def _headroom_max_memory(headroom_frac=0.10):
    """Free-VRAM budget per GPU, minus a headroom fraction for runtime buffers."""
    mm = {}
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        usable = int(free * (1.0 - headroom_frac))
        mm[i] = usable
    return mm


def balanced_device_map(model_id, dtype=torch.float16, no_split=None):
    """Compute a device_map spread across visible GPUs, no CPU offload."""
    cfg = AutoConfig.from_pretrained(model_id)
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype)
    max_memory = _headroom_max_memory()
    # no cpu key => infer refuses to place layers on CPU and errors instead,
    # which is what we want: surface the fit problem rather than hide it.
    return infer_auto_device_map(
        empty,
        max_memory=max_memory,
        dtype=dtype,
        no_split_module_classes=no_split or getattr(empty, "_no_split_modules", None),
    )
