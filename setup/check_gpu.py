# local-ai-stack/setup/check_gpu.py
"""GPU presence check: CUDA available, device count, names."""

import torch


def report():
    ok = torch.cuda.is_available()
    print(f"cuda available: {ok}")
    if not ok:
        print("no CUDA device visible")
        return ok
    n = torch.cuda.device_count()
    print(f"device count: {n}")
    for i in range(n):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")
    return ok


if __name__ == "__main__":
    report()
