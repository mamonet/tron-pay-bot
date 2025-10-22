# repo path: cli.py
# Single entry point for the stack: check-gpu, serve, agent, bench.
from __future__ import annotations

import argparse
import sys


def _cmd_check_gpu(args: argparse.Namespace) -> int:
    from setup.check_gpu import main as check_main
    return check_main()


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    # Import by string so uvicorn owns the app lifecycle (reload, workers).
    uvicorn.run("serve.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from agent.example_agent import run_agent
    run_agent(task=args.task, api_url=args.api_url)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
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
