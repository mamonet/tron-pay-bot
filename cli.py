# repo path: cli.py
# Single entry point for the stack: check-gpu, serve, agent, bench.
from __future__ import annotations

import argparse
import os
import sys


def _ensure_gpu_visibility() -> None:
    # WSL2 quirk: the GPU is passed through via /dev/dxg and libcuda from
    # /usr/lib/wsl/lib, but CUDA_VISIBLE_DEVICES is often unset or inherited empty
    # from the Windows env, which hides every device and silently drops you onto CPU.
    # Default it to "0" when unset. An explicit empty string is left alone: that's a
    # deliberate "CPU only" request.
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Under WSL2, `nvidia-smi` lives at /usr/lib/wsl/lib and is not always on PATH.
    # It reports the Windows driver view; torch still uses the WSL CUDA runtime. If
    # you see the GPU in `nvidia-smi` but torch reports CPU, check CUDA_VISIBLE_DEVICES
    # and that the wsl lib dir is on PATH/LD_LIBRARY_PATH.
    if _is_wsl():
        wsl_lib = "/usr/lib/wsl/lib"
        path = os.environ.get("PATH", "")
        if os.path.isdir(wsl_lib) and wsl_lib not in path.split(os.pathsep):
            os.environ["PATH"] = os.pathsep.join([path, wsl_lib]) if path else wsl_lib


def _is_wsl() -> bool:
    if "WSL_DISTRO_NAME" in os.environ or "WSL_INTEROP" in os.environ:
        return True
    try:
        with open("/proc/version", "r", encoding="utf-8") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def _cmd_check_gpu(args: argparse.Namespace) -> int:
    _ensure_gpu_visibility()
    from setup.check_gpu import main as check_main
    return check_main()


def _cmd_serve(args: argparse.Namespace) -> int:
    _ensure_gpu_visibility()
    import uvicorn
    # Import by string so uvicorn owns the app lifecycle (reload, workers).
    uvicorn.run("serve.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from agent.example_agent import run_agent
    run_agent(task=args.task, api_url=args.api_url)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    _ensure_gpu_visibility()
    from bench.benchmark import run_bench
    run_bench(model_id=args.model, quant=args.quant, batch_size=args.batch)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-ai-stack")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("check-gpu", help="report CUDA/GPU status").set_defaults(
        func=_cmd_check_gpu
    )

    s = sub.add_parser("serve", help="run the inference API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=_cmd_serve)

    a = sub.add_parser("agent", help="run the tool-calling agent")
    a.add_argument("task", help="task prompt for the agent")
    a.add_argument("--api-url", default="http://127.0.0.1:8000")
    a.set_defaults(func=_cmd_agent)

    b = sub.add_parser("bench", help="benchmark a model+quant")
    b.add_argument("--model", required=True)
    b.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
    b.add_argument("--batch", type=int, default=1)
    b.set_defaults(func=_cmd_bench)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
