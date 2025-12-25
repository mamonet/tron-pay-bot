# repo path: tests/test_agent.py
# Agent-loop tests. The model is a scripted `generate` callable, so no API/torch is
# touched. Checks: a tool runs and the loop terminates on a final answer, and the
# repeated-call guard stops an agent that keeps emitting the same tool call.
import sys
from unittest.mock import MagicMock

import pytest

for _name in ("torch", "transformers", "bitsandbytes", "accelerate", "pynvml"):
    sys.modules.setdefault(_name, MagicMock(name=_name))

from agent import example_agent  # noqa: E402
from agent.tools import ToolRegistry  # noqa: E402


def _tools():
    reg = ToolRegistry()

    @reg.register("upper")
    def upper(arg: str) -> str:
        return arg.upper()

    return reg


def _scripted(responses):
    # Return each response in turn; repeat the last once exhausted.
    it = iter(responses)
    last = {"v": ""}

    def gen(prompt: str) -> str:
        try:
            last["v"] = next(it)
        except StopIteration:
            pass
        return last["v"]

    return gen


def test_agent_runs_tool_and_terminates():
    gen = _scripted(
        [
            "TOOL: upper(hello)",          # step 1: call the tool
            "FINAL: done, got HELLO",      # step 2: finish
        ]
    )
    result = example_agent.run_agent(
        task="uppercase hello",
        generate=gen,
        tools=_tools(),
        max_steps=8,
    )
    assert result.terminated is True
    assert "HELLO" in result.answer
    # The tool actually ran and its output was fed back.
    assert any(step.tool == "upper" and step.output == "HELLO" for step in result.steps)


def test_repeated_call_guard_trips():
    # Model never finishes; keeps emitting the identical tool call.
    gen = _scripted(["TOOL: upper(loop)"])
    result = example_agent.run_agent(
        task="loop forever",
        generate=gen,
        tools=_tools(),
        max_steps=50,
    )
    # Guard stops it well before max_steps, not by exhausting the step budget.
    assert result.terminated is True
    assert result.stop_reason == "repeated_call_guard"
    assert len(result.steps) < 50


def test_unknown_tool_is_reported_not_raised():
    gen = _scripted(["TOOL: nope(x)", "FINAL: gave up"])
    result = example_agent.run_agent(
        task="call missing tool",
        generate=gen,
        tools=_tools(),
        max_steps=8,
    )
    assert result.terminated is True
    assert any("unknown tool" in (step.output or "").lower() for step in result.steps)
