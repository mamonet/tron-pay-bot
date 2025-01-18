# local-ai-stack/setup/check_gpu.py
"""GPU check: availability, count, name, compute capability, VRAM."""

import torch


def _gib(n):
    return n / (1024 ** 3)


def report():
    ok = torch.cuda.is_available()
    print(f"cuda available: {ok}")
    if not ok:
        print("no CUDA device visible")
        return ok
    n = torch.cuda.device_count()
    print(f"device count: {n}")
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        cap = torch.cuda.get_device_capability(i)  # (major, minor)
        free, total = torch.cuda.mem_get_info(i)
        print(f"  [{i}] {name}  sm_{cap[0]}{cap[1]}")
        print(f"       vram total {_gib(total):.1f} GiB, free {_gib(free):.1f} GiB")
    return ok


if __name__ == "__main__":
    report()
