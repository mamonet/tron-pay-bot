# local-ai-stack/setup/check_gpu.py
"""GPU check: availability, count, name, capability, VRAM, and a real
placement probe.

is_available() and mem_get_info() can report a healthy device while an
allocation still lands on CPU (driver/runtime mismatch, wrong build of torch,
CUDA_VISIBLE_DEVICES masking, WSL passthrough quirks). The only reliable
signal is to allocate a tensor, move it to cuda, and confirm .is_cuda plus a
compute op. That probe is what catches a silent CPU fallback.
"""

import torch


def _gib(n):
    return n / (1024 ** 3)


def probe_device(index=0):
    """Actually place a tensor on cuda and run an op. Returns True only if it
    lands and computes on the GPU."""
    try:
        dev = torch.device(f"cuda:{index}")
        t = torch.ones(1024, 1024, device=dev)
        out = (t @ t).sum()
        torch.cuda.synchronize(dev)
        landed = out.is_cuda and out.device.index == index
        del t, out
        torch.cuda.empty_cache()
        return landed
    except Exception as e:  # allocation/kernel failure => not usable
        print(f"  probe failed on cuda:{index}: {e}")
        return False


def report():
    ok = torch.cuda.is_available()
    print(f"cuda available: {ok}")
    if not ok:
        print("no CUDA device visible; tensors will run on CPU")
        return False
    n = torch.cuda.device_count()
    print(f"device count: {n}")
    all_good = True
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        cap = torch.cuda.get_device_capability(i)
        free, total = torch.cuda.mem_get_info(i)
        placed = probe_device(i)
        all_good = all_good and placed
        print(f"  [{i}] {name}  sm_{cap[0]}{cap[1]}")
        print(f"       vram total {_gib(total):.1f} GiB, free {_gib(free):.1f} GiB")
        print(f"       placement probe: {'OK on GPU' if placed else 'FELL BACK / FAILED'}")
    if not all_good:
        print("warning: at least one device did not accept a tensor; "
              "check torch CUDA build and CUDA_VISIBLE_DEVICES")
    return all_good


if __name__ == "__main__":
    raise SystemExit(0 if report() else 1)
