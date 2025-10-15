<!-- repo path: setup/environment.md -->
# Environment setup

Target: one CUDA workstation (bare-metal Linux, Windows, or WSL2) with an NVIDIA GPU.
This covers the driver, CUDA toolkit, and Python framework install, plus the WSL2
GPU-passthrough gotchas.

## 1. NVIDIA driver

Install a recent driver (>= 550 for CUDA 12.4). Verify:

```
nvidia-smi
```

You should see the GPU, driver version, and the CUDA version the driver supports.
The "CUDA Version" in this output is the max the driver supports, not what you have
installed.

## 2. CUDA toolkit

For PyTorch you usually do NOT need a system CUDA toolkit; the pip wheels bundle the
runtime. Only install the toolkit if you compile custom kernels. If you do, match the
major version to the torch wheel (e.g. cu124) and put it on PATH:

```
export PATH=/usr/local/cuda-12.4/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH
```

## 3. Python + frameworks

Python 3.10+. Use a venv:

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Install the CUDA build of torch first, then the rest. The default PyPI torch wheel is
CPU-only on some platforms, so pull from the CUDA index:

```
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

`bitsandbytes` provides the 4-bit/8-bit kernels used by the loader. It ships CUDA
binaries; if it imports but reports "no GPU support", it picked the CPU build - reinstall
with a CUDA-matched wheel.

## 4. Verify the GPU is actually used

Do not trust import success. Run:

```
python -m cli check-gpu
```

This checks `torch.cuda.is_available()`, device count/name/capability, total/free VRAM,
and allocates a tensor to confirm it lands on `cuda` (not silently on CPU).

## 5. WSL2 GPU passthrough

WSL2 can use the Windows GPU, but the plumbing is different from bare metal:

- Install the NVIDIA **Windows** driver (the one with WSL support). Do NOT install a
  Linux driver inside the WSL distro - it breaks the passthrough.
- The GPU is exposed through `/dev/dxg`; the CUDA userspace libs live in
  `/usr/lib/wsl/lib`. That dir must be on `PATH`/`LD_LIBRARY_PATH`. `cli.py` adds it
  automatically when it detects WSL.
- `nvidia-smi` under WSL is a shim at `/usr/lib/wsl/lib/nvidia-smi` that reports the
  Windows driver's view. It may not be on `PATH` by default. Seeing the GPU there means
  passthrough works; it does not prove torch sees it.
- `CUDA_VISIBLE_DEVICES` is sometimes inherited empty from the Windows environment,
  which hides all devices and drops you to CPU. `cli.py` defaults it to `0` when unset.
  Set it explicitly to select a specific GPU.
- Keep the distro and `wsl` updated (`wsl --update`); old kernels lack `/dev/dxg`.
