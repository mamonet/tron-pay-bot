# local-ai-stack/serve/placement.py
"""Verify a loaded model actually sits on CUDA, not CPU."""

import torch


def assert_on_cuda(model):
    """Raise if any parameter landed on CPU. device_map='auto' can offload to
    CPU/disk silently when VRAM is short; that turns 'it works' into 'it crawls'.
    """
    devices = {p.device.type for p in model.parameters()}
    if "cpu" in devices or not torch.cuda.is_available():
        raise RuntimeError(f"model not fully on cuda, devices seen: {devices}")
    return True
