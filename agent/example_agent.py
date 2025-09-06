# local-ai-stack/agent/example_agent.py
"""Multi-step reasoning + tool loop over the local /generate API, with
termination guards.

Loop-termination fix: small local models get stuck repeating the same tool
call forever (same name+arg), or emit no actionable line at all, burning the
whole step budget and VRAM. Guards:
  - dedupe: if a (tool, arg) pair repeats, stop calling it and inject a nudge
    with the prior result instead of running it again.
  - progress: if a step produces neither a tool call nor an answer, count it
    as a stall; a few stalls end the loop.
  - hard max_steps cap always applies.
Loop exits with the best answer seen, or a clear give-up message.
"""

import re

import requests

from .tools import run_tool

API = "http://127.0.0.1:8000/generate"
TOOL_RE = re.compile(r"^TOOL:\s*(\w+):\s*(.*)$", re.M)
ANSWER_RE = re.compile(r"^ANSWER:\s*(.*)$", re.M)

SYSTEM = (
    "Solve the question step by step. Each step, reason then optionally call a tool.\n"
    "Format:\n"
    "THOUGHT: <your reasoning>\n"
    "TOOL: <name>: <argument>   (optional)\n"
    "When you have enough to answer:\n"
    "ANSWER: <final answer>\n"
    "Do not repeat a tool call you already made; use the earlier RESULT.\n"
    "Tools: calculator, search.\n"
)


def call_model(prompt, max_tokens=256):
    r = requests.post(
        API,
        json={"prompt": prompt, "max_tokens": max_tokens, "stop": ["RESULT:"]},
    )
    r.raise_for_status()
    return r.json()["text"]


def run(question, max_steps=8, max_stalls=2, verbose=False):
    prompt = f"{SYSTEM}\nQuestion: {question}\n"
    seen = {}          # (tool, arg) -> result, dedupe repeated calls
    stalls = 0
    for step in range(max_steps):
        out = call_model(prompt).strip()
        prompt += out + "\n"
        if verbose:
            print(f"--- step {step} ---\n{out}")

        m = ANSWER_RE.search(out)
        if m:
            return m.group(1).strip()

        t = TOOL_RE.search(out)
        if not t:
            stalls += 1
            if stalls > max_stalls:
                return "[stopped: model made no progress]"
            prompt += "RESULT: (no tool call parsed; give an ANSWER or a valid TOOL line)\n"
            continue

        key = (t.group(1), t.group(2).strip())
        if key in seen:
            # repeated identical call: don't rerun, feed prior result + nudge.
            prompt += (f"RESULT: {seen[key]}\n"
                       "NOTE: this tool+argument was already used; answer now.\n")
            continue

        result = run_tool(*key)
        seen[key] = result
        prompt += f"RESULT: {result}\n"

    return "[no answer within step budget]"


if __name__ == "__main__":
    import sys
    print(run(" ".join(sys.argv[1:]) or "What is 2+2?", verbose=True))
